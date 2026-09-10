from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import traceback
import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import ParameterGrid

from bci_mi_benchmark.data.epoch_cache import load_epoch_cache, validate_completed_cache_manifest
from bci_mi_benchmark.data.provenance import sha256_file
from bci_mi_benchmark.evaluation.splits import make_inner_inter, make_inner_within
from bci_mi_benchmark.evaluation.tasks import TASK_LABELS, filter_indices_for_task
from bci_mi_benchmark.features.representations import (
    ACTIVE_FAMILIES, LEARNED_FAMILIES, REPRESENTATION_CANDIDATES, RUNNER_FAMILIES,
    fit_representation,
)
from bci_mi_benchmark.models.classifiers import model_and_grid
from bci_mi_benchmark.selection.sbs import sequential_backward_select
from bci_mi_benchmark.validation.leakage_checks import FitScopeAudit, assert_disjoint
from bci_mi_benchmark.validation.result_validation import (
    validate_prediction_row,
    validate_results_file,
    validate_row_boundaries,
    validate_saved_results,
)

REGIMES = ("strict_nested", "relaxed")
ANALYSES = ("inter_subject", "within_subject")
TASKS = ("left_right", "rest_left", "rest_right", "three_class")
MODELS = ("LDA", "KNN", "SVM")
CONDITIONS = ("A", "C")

_RUNNER_WORKER_CACHE = None
_RUNNER_FEATURE_CACHE = {}
_RUNNER_FEATURE_CACHE_CONTEXT = None


def _init_runner_worker(cache_path: str) -> None:
    global _RUNNER_WORKER_CACHE, _RUNNER_FEATURE_CACHE, _RUNNER_FEATURE_CACHE_CONTEXT
    import mne
    mne.set_log_level("ERROR")
    _RUNNER_WORKER_CACHE = load_epoch_cache(cache_path)
    _RUNNER_FEATURE_CACHE = {}
    _RUNNER_FEATURE_CACHE_CONTEXT = id(_RUNNER_WORKER_CACHE["X_epochs"])


def _run_outer_row_process(kwargs: dict) -> dict:
    if _RUNNER_WORKER_CACHE is None:
        raise RuntimeError("runner worker cache was not initialized")
    return run_outer_row(cache=_RUNNER_WORKER_CACHE, **kwargs)


def _run_outer_bundle_process(bundle: list[tuple[tuple, dict]]) -> list[tuple[tuple, dict]]:
    """Run all model/condition rows for one split while sharing fitted features."""
    global _RUNNER_FEATURE_CACHE
    if _RUNNER_WORKER_CACHE is None:
        raise RuntimeError("runner worker cache was not initialized")
    _RUNNER_FEATURE_CACHE = {}
    return [
        (key, run_outer_row(cache=_RUNNER_WORKER_CACHE, **kwargs))
        for key, kwargs in bundle
    ]


def _row_key(row: dict) -> tuple:
    return (
        row["feature_family"],
        row["regime"],
        row["analysis"],
        row["task"],
        row["model"],
        row["condition"],
        str(row["outer_fold"]),
        int(row["subject"]),
    )


def _row_key_digest(key: tuple) -> str:
    payload = json.dumps(list(key), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _checkpoint_config(
    *, families, regimes, analyses, tasks, models, conditions, outer_number, require_full,
) -> dict:
    return {
        "families": list(families),
        "regimes": list(regimes),
        "analyses": list(analyses),
        "tasks": list(tasks),
        "models": list(models),
        "conditions": list(conditions),
        "outer_number": outer_number,
        "require_full": bool(require_full),
    }


def _load_or_init_checkpoint(
    checkpoint_dir: Path,
    *,
    cache_sha: str,
    split_sha: str,
    git_commit: str,
    run_id: str,
    config: dict,
    resume: bool,
) -> tuple[dict[tuple, dict], dict]:
    manifest_path = checkpoint_dir / "manifest.json"
    rows_dir = checkpoint_dir / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    expected = {
        "schema_version": 1,
        "cache_file_sha256": cache_sha,
        "split_manifest_sha256": split_sha,
        "git_commit": git_commit,
        "run_id": run_id,
        "config": config,
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not resume:
            raise ValueError("checkpoint exists; resume is disabled")
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise ValueError(f"checkpoint provenance/config mismatch for {key}")
    else:
        manifest = {
            **expected,
            "status": "IN_PROGRESS",
            "completed_row_count": 0,
            "completed_row_keys": [],
        }
        _atomic_write_json(manifest_path, manifest)

    rows = {}
    for row_path in sorted(rows_dir.glob("*.json")):
        row = json.loads(row_path.read_text(encoding="utf-8"))
        validate_saved_results(
            [row],
            cache_sha256=cache_sha,
            split_manifest_sha256=split_sha,
            expected_families=(row["feature_family"],),
            require_full=False,
            expected_git_commit=git_commit,
            expected_run_id=run_id,
        )
        key = _row_key(row)
        expected_filename = f"{_row_key_digest(key)}.json"
        if row_path.name != expected_filename:
            raise ValueError(f"checkpoint row filename/key mismatch: {row_path.name}")
        if key in rows:
            raise ValueError(f"duplicate checkpoint row {key}")
        rows[key] = row

    manifest["completed_row_count"] = len(rows)
    manifest["completed_row_keys"] = [list(key) for key in sorted(rows, key=str)]
    _atomic_write_json(manifest_path, manifest)
    return rows, manifest


def _checkpoint_row(
    checkpoint_dir: Path,
    row: dict,
    rows: dict[tuple, dict],
    manifest: dict,
    *,
    cache_sha: str,
    split_sha: str,
    git_commit: str,
    run_id: str,
) -> None:
    validate_prediction_row(row)
    validate_row_boundaries(row)
    validate_saved_results(
        [row],
        cache_sha256=cache_sha,
        split_manifest_sha256=split_sha,
        expected_families=(row["feature_family"],),
        require_full=False,
        expected_git_commit=git_commit,
        expected_run_id=run_id,
    )
    key = _row_key(row)
    row_path = checkpoint_dir / "rows" / f"{_row_key_digest(key)}.json"
    _atomic_write_json(row_path, row)
    rows[key] = row
    manifest["status"] = "IN_PROGRESS"
    manifest["completed_row_count"] = len(rows)
    manifest["completed_row_keys"] = [list(item) for item in sorted(rows, key=str)]
    _atomic_write_json(checkpoint_dir / "manifest.json", manifest)


def macro_f1(y, p):
    return float(f1_score(y, p, average="macro", zero_division=0))


def _jsonable_params(params: dict) -> dict:
    out = {}
    for key, value in params.items():
        if isinstance(value, np.generic):
            value = value.item()
        out[str(key)] = value
    return out


def _fit_rep(
    family, rep_params, X_epochs, y, fit_local_indices, eval_local_indices, global_indices,
    sfreq, channel_names, audit, phase, outer_train_global, outer_test_global,
):
    global _RUNNER_FEATURE_CACHE, _RUNNER_FEATURE_CACHE_CONTEXT
    fit_local_indices = np.asarray(fit_local_indices, dtype=int)
    eval_local_indices = np.asarray(eval_local_indices, dtype=int)
    fit_global = global_indices[fit_local_indices]
    if family in LEARNED_FAMILIES:
        audit.record(phase, fit_global, outer_train_global, outer_test_global)
    cache_key = (
        family,
        phase,
        tuple(int(x) for x in fit_global.tolist()),
        tuple(int(x) for x in global_indices[eval_local_indices].tolist()),
        tuple(sorted((str(key), value) for key, value in rep_params.items())),
    )
    if cache_key in _RUNNER_FEATURE_CACHE:
        X_fit_feat, X_eval_feat, names = _RUNNER_FEATURE_CACHE[cache_key]
        return X_fit_feat, X_eval_feat, list(names)
    X_fit = X_epochs[fit_local_indices]
    X_eval = X_epochs[eval_local_indices]
    fitted, X_fit_feat, names = fit_representation(
        family,
        rep_params,
        X_fit,
        y[fit_local_indices],
        sfreq,
        channel_names,
    )
    X_eval_feat, eval_names = fitted.transform(X_eval)
    if list(names) != list(eval_names):
        raise AssertionError("representation feature-name mismatch")
    _RUNNER_FEATURE_CACHE[cache_key] = (X_fit_feat, X_eval_feat, tuple(names))
    return X_fit_feat, X_eval_feat, list(names)


def _fit_outer_representation(
    *, family, rep_params, X_train, y_train, X_test, sfreq, channel_names,
    train_global, test_global, audit, outer_train_global, outer_test_global,
):
    """Fit on the outer training array and transform the separate outer-test array."""
    global _RUNNER_FEATURE_CACHE
    if family in LEARNED_FAMILIES:
        audit.record("outer_refit", train_global, outer_train_global, outer_test_global)
    cache_key = (
        family,
        "outer_refit",
        tuple(int(x) for x in np.asarray(train_global, dtype=int).tolist()),
        tuple(int(x) for x in np.asarray(test_global, dtype=int).tolist()),
        tuple(sorted((str(key), value) for key, value in rep_params.items())),
    )
    if cache_key in _RUNNER_FEATURE_CACHE:
        X_fit_feat, X_test_feat, names = _RUNNER_FEATURE_CACHE[cache_key]
        return X_fit_feat, X_test_feat, list(names)
    fitted, X_fit_feat, names = fit_representation(
        family, rep_params, X_train, y_train, sfreq, channel_names
    )
    X_test_feat, test_names = fitted.transform(X_test)
    if list(names) != list(test_names):
        raise AssertionError("outer representation feature-name mismatch")
    _RUNNER_FEATURE_CACHE[cache_key] = (X_fit_feat, X_test_feat, tuple(names))
    return X_fit_feat, X_test_feat, list(names)


def _score_model(model, params, train_X, train_y, eval_X, eval_y, subset):
    fitted = clone(model).set_params(**params)
    fitted.fit(train_X[:, subset], train_y)
    return macro_f1(eval_y, fitted.predict(eval_X[:, subset]))


def _combine_integrated_blocks(blocks):
    """Concatenate the three independently fit representation blocks."""
    (bp_train, bp_eval, bp_names), (csp_train, csp_eval, csp_names), (fbcsp_train, fbcsp_eval, fbcsp_names) = blocks
    names = (
        [f"sensorimotor_bp::{name}" for name in bp_names]
        + [f"csp::{name}" for name in csp_names]
        + [f"fbcsp::{name}" for name in fbcsp_names]
    )
    return (
        np.column_stack([bp_train, csp_train, fbcsp_train]),
        np.column_stack([bp_eval, csp_eval, fbcsp_eval]),
        names,
    )


def _fit_integrated_blocks(
    *, X_epochs, y, fit_local_indices, eval_local_indices, global_indices,
    sfreq, channel_names, audit, phase, outer_train_global, outer_test_global,
):
    """Fit each integrated component setting once and reuse it across 9 combinations."""
    bp = _fit_rep(
        "sensorimotor_bp", {}, X_epochs, y, fit_local_indices, eval_local_indices, global_indices,
        sfreq, channel_names, audit, phase, outer_train_global, outer_test_global,
    )
    csp = {}
    for n_components in (4, 6, 8):
        csp[n_components] = _fit_rep(
            "csp", {"n_components": n_components}, X_epochs, y,
            fit_local_indices, eval_local_indices, global_indices,
            sfreq, channel_names, audit, phase, outer_train_global, outer_test_global,
        )
    fbcsp = {}
    for n_components in (4, 6, 8):
        fbcsp[n_components] = _fit_rep(
            "fbcsp", {"n_components": n_components}, X_epochs, y,
            fit_local_indices, eval_local_indices, global_indices,
            sfreq, channel_names, audit, phase, outer_train_global, outer_test_global,
        )
    combined = {}
    for rep_params in REPRESENTATION_CANDIDATES["integrated_3"]:
        blocks = (
            bp,
            csp[int(rep_params["csp_n_components"])],
            fbcsp[int(rep_params["fbcsp_n_components"])],
        )
        X_fit_feat, X_eval_feat, names = _combine_integrated_blocks(blocks)
        combined[tuple(sorted(rep_params.items()))] = (X_fit_feat, X_eval_feat, names)
    return combined


def _choose_best(candidates):
    best = max(float(x["selection_score"]) for x in candidates)
    tied = [x for x in candidates if np.isclose(float(x["selection_score"]), best, rtol=0, atol=1e-12)]
    chosen = tied[0]
    return chosen, len(tied)


def _strict_select(
    *, family, model_name, condition, X_epochs, y, subjects, global_indices,
    inner_splits, sfreq, channel_names, audit, outer_train_global, outer_test_global,
):
    model, grid = model_and_grid(model_name)
    param_candidates = list(ParameterGrid(grid))
    candidates = []

    if family == "integrated_3":
        fold_features_by_rep = {tuple(sorted(rep.items())): [] for rep in REPRESENTATION_CANDIDATES[family]}
        for inner_tr, inner_va, meta in inner_splits:
            combined = _fit_integrated_blocks(
                X_epochs=X_epochs, y=y, fit_local_indices=inner_tr, eval_local_indices=inner_va,
                global_indices=global_indices, sfreq=sfreq, channel_names=channel_names,
                audit=audit, phase="inner_selection", outer_train_global=outer_train_global,
                outer_test_global=outer_test_global,
            )
            for rep_key, (Xtr, Xva, feature_names) in combined.items():
                fold_features_by_rep[rep_key].append((inner_tr, inner_va, Xtr, Xva, meta, feature_names))

        for rep_params in REPRESENTATION_CANDIDATES[family]:
            fold_features = fold_features_by_rep[tuple(sorted(rep_params.items()))]
            feature_names = list(fold_features[0][5])
            if any(list(row[5]) != feature_names for row in fold_features[1:]):
                raise AssertionError("integrated feature space changed across inner folds")
            n_features = len(feature_names)
            for model_params in param_candidates:
                if condition == "A":
                    subset = list(range(n_features))
                    scores = [
                        _score_model(model, model_params, Xtr, y[tr], Xva, y[va], subset)
                        for tr, va, Xtr, Xva, _, _ in fold_features
                    ]
                    sbs = None
                    selection_score = float(np.mean(scores))
                else:
                    def score_subset(subset):
                        scores = [
                            _score_model(model, model_params, Xtr, y[tr], Xva, y[va], subset)
                            for tr, va, Xtr, Xva, _, _ in fold_features
                        ]
                        return float(np.mean(scores))
                    sbs = sequential_backward_select(np.empty((1, n_features)), y[:1], score_subset)
                    subset = list(map(int, sbs["best_subset"]))
                    selection_score = float(sbs["best_score"])

                candidates.append({
                    "representation_params": dict(rep_params),
                    "model_params": _jsonable_params(model_params),
                    "selection_score": selection_score,
                    "selected_feature_indices": subset,
                    "selected_feature_count": len(subset),
                    "feature_names": feature_names,
                    "sbs": sbs,
                })

        chosen, tie_count = _choose_best(candidates)
        compact = [{
            "representation_params": x["representation_params"],
            "model_params": x["model_params"],
            "selection_score": x["selection_score"],
            "selected_feature_count": x["selected_feature_count"],
        } for x in candidates]
        return chosen, tie_count, compact

    for rep_params in REPRESENTATION_CANDIDATES[family]:
        fold_features = []
        feature_names = None
        for inner_tr, inner_va, meta in inner_splits:
            Xtr, Xva, names = _fit_rep(
                family, rep_params, X_epochs, y, inner_tr, inner_va, global_indices,
                sfreq, channel_names, audit, "inner_selection", outer_train_global, outer_test_global,
            )
            if feature_names is None:
                feature_names = names
            elif feature_names != names:
                raise AssertionError("feature space changed across inner folds")
            fold_features.append((inner_tr, inner_va, Xtr, Xva, meta))

        n_features = len(feature_names)
        for model_params in param_candidates:
            if condition == "A":
                subset = list(range(n_features))
                scores = [
                    _score_model(model, model_params, Xtr, y[tr], Xva, y[va], subset)
                    for tr, va, Xtr, Xva, _ in fold_features
                ]
                sbs = None
                selection_score = float(np.mean(scores))
            else:
                def score_subset(subset):
                    scores = [
                        _score_model(model, model_params, Xtr, y[tr], Xva, y[va], subset)
                        for tr, va, Xtr, Xva, _ in fold_features
                    ]
                    return float(np.mean(scores))
                sbs = sequential_backward_select(np.empty((1, n_features)), y[:1], score_subset)
                subset = list(map(int, sbs["best_subset"]))
                selection_score = float(sbs["best_score"])

            candidates.append({
                "representation_params": dict(rep_params),
                "model_params": _jsonable_params(model_params),
                "selection_score": selection_score,
                "selected_feature_indices": subset,
                "selected_feature_count": len(subset),
                "feature_names": feature_names,
                "sbs": sbs,
            })

    chosen, tie_count = _choose_best(candidates)
    compact = [{
        "representation_params": x["representation_params"],
        "model_params": x["model_params"],
        "selection_score": x["selection_score"],
        "selected_feature_count": x["selected_feature_count"],
    } for x in candidates]
    return chosen, tie_count, compact


def _relaxed_select(
    *, family, model_name, condition, X_epochs, y, global_indices,
    sfreq, channel_names, audit, outer_train_global, outer_test_global,
):
    model, grid = model_and_grid(model_name)
    param_candidates = list(ParameterGrid(grid))
    all_local = np.arange(len(y), dtype=int)
    candidates = []

    if family == "integrated_3":
        combined = _fit_integrated_blocks(
            X_epochs=X_epochs, y=y, fit_local_indices=all_local, eval_local_indices=all_local,
            global_indices=global_indices, sfreq=sfreq, channel_names=channel_names,
            audit=audit, phase="relaxed_selection", outer_train_global=outer_train_global,
            outer_test_global=outer_test_global,
        )
        for rep_params in REPRESENTATION_CANDIDATES[family]:
            X_feat, _, feature_names = combined[tuple(sorted(rep_params.items()))]
            feature_names = list(feature_names)
            n_features = len(feature_names)
            for model_params in param_candidates:
                if condition == "A":
                    subset = list(range(n_features))
                    selection_score = _score_model(model, model_params, X_feat, y, X_feat, y, subset)
                    sbs = None
                else:
                    def score_subset(subset):
                        return _score_model(model, model_params, X_feat, y, X_feat, y, subset)
                    sbs = sequential_backward_select(np.empty((1, n_features)), y[:1], score_subset)
                    subset = list(map(int, sbs["best_subset"]))
                    selection_score = float(sbs["best_score"])
                candidates.append({
                    "representation_params": dict(rep_params),
                    "model_params": _jsonable_params(model_params),
                    "selection_score": float(selection_score),
                    "selected_feature_indices": subset,
                    "selected_feature_count": len(subset),
                    "feature_names": feature_names,
                    "sbs": sbs,
                })

        chosen, tie_count = _choose_best(candidates)
        compact = [{
            "representation_params": x["representation_params"],
            "model_params": x["model_params"],
            "selection_score": x["selection_score"],
            "selected_feature_count": x["selected_feature_count"],
            "training_score_saturated": bool(float(x["selection_score"]) >= 1.0 - 1e-12),
        } for x in candidates]
        return chosen, tie_count, compact

    for rep_params in REPRESENTATION_CANDIDATES[family]:
        if family in LEARNED_FAMILIES:
            audit.record("relaxed_selection", global_indices, outer_train_global, outer_test_global)
        fitted_rep, X_feat, feature_names = fit_representation(
            family, rep_params, X_epochs, y, sfreq, channel_names
        )
        feature_names = list(feature_names)
        n_features = len(feature_names)
        for model_params in param_candidates:
            if condition == "A":
                subset = list(range(n_features))
                selection_score = _score_model(model, model_params, X_feat, y, X_feat, y, subset)
                sbs = None
            else:
                def score_subset(subset):
                    return _score_model(model, model_params, X_feat, y, X_feat, y, subset)
                sbs = sequential_backward_select(np.empty((1, n_features)), y[:1], score_subset)
                subset = list(map(int, sbs["best_subset"]))
                selection_score = float(sbs["best_score"])
            candidates.append({
                "representation_params": dict(rep_params),
                "model_params": _jsonable_params(model_params),
                "selection_score": float(selection_score),
                "selected_feature_indices": subset,
                "selected_feature_count": len(subset),
                "feature_names": feature_names,
                "sbs": sbs,
            })

    chosen, tie_count = _choose_best(candidates)
    compact = [{
        "representation_params": x["representation_params"],
        "model_params": x["model_params"],
        "selection_score": x["selection_score"],
        "selected_feature_count": x["selected_feature_count"],
        "training_score_saturated": bool(float(x["selection_score"]) >= 1.0 - 1e-12),
    } for x in candidates]
    return chosen, tie_count, compact


def run_outer_row(
    *, cache, split_row, split_manifest_sha256, cache_file_sha256, family, regime,
    analysis, task, model_name, condition, git_commit="UNSPECIFIED", run_id="UNSPECIFIED",
):
    global _RUNNER_FEATURE_CACHE, _RUNNER_FEATURE_CACHE_CONTEXT
    X_all = cache["X_epochs"]
    cache_context = id(X_all)
    if _RUNNER_FEATURE_CACHE_CONTEXT != cache_context:
        _RUNNER_FEATURE_CACHE = {}
        _RUNNER_FEATURE_CACHE_CONTEXT = cache_context
    y_all = cache["y"].astype(int)
    subjects_all = cache["subjects"].astype(int)
    sfreq = float(cache["sfreq"][0])
    channel_names = tuple(map(str, cache["channel_names"].tolist()))

    outer_train = filter_indices_for_task(np.asarray(split_row["train_indices"], dtype=int), y_all, task)
    outer_test = filter_indices_for_task(np.asarray(split_row["test_indices"], dtype=int), y_all, task)
    assert_disjoint(outer_train, outer_test)

    X_train = X_all[outer_train]
    y_train = y_all[outer_train]
    subjects_train = subjects_all[outer_train]
    X_test = X_all[outer_test]
    y_test = y_all[outer_test]

    audit = FitScopeAudit()
    inner_rows = []
    if regime == "strict_nested":
        if analysis == "inter_subject":
            inner_splits = make_inner_inter(subjects_train)
        else:
            inner_splits = make_inner_within(y_train, int(split_row["subject"]), int(split_row["outer_fold"]))
        for tr, va, meta in inner_splits:
            row = {
                **meta,
                "train_indices": outer_train[np.asarray(tr, dtype=int)].tolist(),
                "validation_indices": outer_train[np.asarray(va, dtype=int)].tolist(),
            }
            inner_rows.append(row)
        chosen, config_tie_count, candidate_summary = _strict_select(
            family=family, model_name=model_name, condition=condition,
            X_epochs=X_train, y=y_train, subjects=subjects_train, global_indices=outer_train,
            inner_splits=inner_splits, sfreq=sfreq, channel_names=channel_names, audit=audit,
            outer_train_global=outer_train, outer_test_global=outer_test,
        )
        selection_source = "inner_macro_f1"
    else:
        chosen, config_tie_count, candidate_summary = _relaxed_select(
            family=family, model_name=model_name, condition=condition,
            X_epochs=X_train, y=y_train, global_indices=outer_train,
            sfreq=sfreq, channel_names=channel_names, audit=audit,
            outer_train_global=outer_train, outer_test_global=outer_test,
        )
        selection_source = "outer_training_resubstitution_macro_f1"

    rep_params = chosen["representation_params"]
    if family == "integrated_3":
        bp = _fit_outer_representation(
            family="sensorimotor_bp", rep_params={}, X_train=X_train, y_train=y_train,
            X_test=X_test, sfreq=sfreq, channel_names=channel_names,
            train_global=outer_train, test_global=outer_test, audit=audit,
            outer_train_global=outer_train, outer_test_global=outer_test,
        )
        csp = {}
        for n_components in (4, 6, 8):
            csp[n_components] = _fit_outer_representation(
                family="csp", rep_params={"n_components": n_components},
                X_train=X_train, y_train=y_train, X_test=X_test, sfreq=sfreq,
                channel_names=channel_names, train_global=outer_train,
                test_global=outer_test, audit=audit, outer_train_global=outer_train,
                outer_test_global=outer_test,
            )
        fbcsp = {}
        for n_components in (4, 6, 8):
            fbcsp[n_components] = _fit_outer_representation(
                family="fbcsp", rep_params={"n_components": n_components},
                X_train=X_train, y_train=y_train, X_test=X_test, sfreq=sfreq,
                channel_names=channel_names, train_global=outer_train,
                test_global=outer_test, audit=audit, outer_train_global=outer_train,
                outer_test_global=outer_test,
            )
        blocks = (
            bp,
            csp[int(rep_params["csp_n_components"])],
            fbcsp[int(rep_params["fbcsp_n_components"])],
        )
        X_train_feat, X_test_feat, feature_names = _combine_integrated_blocks(blocks)
        feature_names = list(feature_names)
    else:
        if family in LEARNED_FAMILIES:
            audit.record("outer_refit", outer_train, outer_train, outer_test)
        fitted_rep, X_train_feat, feature_names = fit_representation(
            family, rep_params, X_train, y_train, sfreq, channel_names
        )
        X_test_feat, feature_names_test = fitted_rep.transform(X_test)
        feature_names = list(feature_names)
        if feature_names != list(feature_names_test):
            raise AssertionError("outer representation feature-name mismatch")

    subset = list(map(int, chosen["selected_feature_indices"]))
    model, _ = model_and_grid(model_name)
    fitted_model = clone(model).set_params(**chosen["model_params"])
    fitted_model.fit(X_train_feat[:, subset], y_train)
    pred = fitted_model.predict(X_test_feat[:, subset]).astype(int)
    labels = list(TASK_LABELS[task])

    row = {
        "schema_version": 2,
        "run_id": str(run_id),
        "git_commit": str(git_commit),
        "split_id": f"{analysis}:S{int(split_row['subject'])}:{split_row['outer_fold']}",
        "feature_family": family,
        "regime": regime,
        "analysis": analysis,
        "task": task,
        "model": model_name,
        "condition": condition,
        "subject": int(split_row["subject"]),
        "outer_fold": split_row["outer_fold"],
        "cache_file_sha256": cache_file_sha256,
        "split_manifest_sha256": split_manifest_sha256,
        "train_indices": outer_train.tolist(),
        "test_indices": outer_test.tolist(),
        "n_train": int(len(outer_train)),
        "n_test": int(len(outer_test)),
        "inner_splits": inner_rows,
        "selection_score_source": selection_source,
        "selection_score": float(chosen["selection_score"]),
        "configuration_tie_count": int(config_tie_count),
        "configuration_tie_rule": "stable configured representation/model-grid order",
        "selection_candidates": candidate_summary,
        "representation_params": rep_params,
        "representation_feature_count": int(len(feature_names)),
        "model_params": chosen["model_params"],
        "selected_feature_indices": subset,
        "selected_feature_names": [feature_names[i] for i in subset],
        "selected_feature_count": int(len(subset)),
        "sbs": chosen["sbs"],
        "fit_scope_records": audit.as_list(),
        "y_true": y_test.tolist(),
        "y_pred": pred.tolist(),
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_f1": macro_f1(y_test, pred),
        "confusion_labels": labels,
        "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist(),
        "relaxed_selection_saturated": bool(regime == "relaxed" and float(chosen["selection_score"]) >= 1.0 - 1e-12),
    }
    return row


def _load_split_manifest(path: str | Path, cache_sha: str) -> tuple[dict, str]:
    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    split_sha = sha256_file(path)
    if manifest.get("cache_file_sha256") != cache_sha:
        raise ValueError("split manifest is not bound to the supplied cache SHA")
    if manifest.get("outer_seed") != 42:
        raise ValueError("split manifest outer seed must be 42")
    return manifest, split_sha


def run_benchmark(
    cache_path: str | Path,
    cache_manifest_path: str | Path,
    split_manifest_path: str | Path,
    output_jsonl: str | Path,
    validation_json: str | Path,
    *,
    git_commit: str,
    run_id: str | None = None,
    families=ACTIVE_FAMILIES,
    regimes=REGIMES,
    analyses=ANALYSES,
    tasks=TASKS,
    models=MODELS,
    conditions=CONDITIONS,
    outer_number: int | None = None,
    require_full: bool = False,
    checkpoint_dir: str | Path | None = None,
    resume: bool = False,
    workers: int = 1,
):
    global _RUNNER_FEATURE_CACHE, _RUNNER_FEATURE_CACHE_CONTEXT
    import mne
    mne.set_log_level("ERROR")
    cache_path = Path(cache_path)
    cache_sha = sha256_file(cache_path)
    validate_completed_cache_manifest(cache_path, cache_manifest_path)
    cache = load_epoch_cache(cache_path)
    split_manifest, split_sha = _load_split_manifest(split_manifest_path, cache_sha)
    git_commit = str(git_commit).lower()
    if len(git_commit) != 40 or any(c not in "0123456789abcdef" for c in git_commit):
        raise ValueError("git_commit must be an exact 40-character hexadecimal commit SHA")
    if int(workers) < 1:
        raise ValueError("workers must be at least 1")
    workers = int(workers)
    if resume and checkpoint_dir is None:
        raise ValueError("resume requires checkpoint_dir")
    if run_id is None:
        run_id = f"{git_commit[:12]}-{cache_sha[:12]}-{split_sha[:12]}"
    config = _checkpoint_config(
        families=families,
        regimes=regimes,
        analyses=analyses,
        tasks=tasks,
        models=models,
        conditions=conditions,
        outer_number=outer_number,
        require_full=require_full,
    )
    checkpoint = None
    checkpoint_rows = {}
    checkpoint_manifest = None
    if checkpoint_dir is not None:
        checkpoint = Path(checkpoint_dir)
        checkpoint_rows, checkpoint_manifest = _load_or_init_checkpoint(
            checkpoint,
            cache_sha=cache_sha,
            split_sha=split_sha,
            git_commit=git_commit,
            run_id=run_id,
            config=config,
            resume=resume,
        )

    jobs = []
    for family in families:
        if family not in RUNNER_FAMILIES:
            raise ValueError(f"inactive/unknown feature family: {family}")
        for regime in regimes:
            for analysis in analyses:
                splits = split_manifest[analysis]
                if outer_number is not None:
                    if outer_number < 1 or outer_number > len(splits):
                        raise ValueError("outer_number outside available split range")
                    splits = [splits[outer_number - 1]]
                for task in tasks:
                    for model_name in models:
                        for condition in conditions:
                            for split_row in splits:
                                key = (
                                    family,
                                    regime,
                                    analysis,
                                    task,
                                    model_name,
                                    condition,
                                    str(split_row["outer_fold"]),
                                    int(split_row["subject"]),
                                )
                                if key in checkpoint_rows:
                                    continue
                                jobs.append((key, {
                                    "split_row": split_row,
                                    "split_manifest_sha256": split_sha,
                                    "cache_file_sha256": cache_sha,
                                    "family": family,
                                    "regime": regime,
                                    "analysis": analysis,
                                    "task": task,
                                    "model_name": model_name,
                                    "condition": condition,
                                    "git_commit": git_commit,
                                    "run_id": run_id,
                                }))

    integrated_bundles = []
    if tuple(families) == ("integrated_3",):
        grouped = {}
        for key, kwargs in jobs:
            bundle_key = (key[0], key[1], key[2], key[3], str(key[6]), int(key[7]))
            grouped.setdefault(bundle_key, []).append((key, kwargs))
        integrated_bundles = list(grouped.values())

    def save_completed_row(key, row):
        if _row_key(row) != key:
            raise AssertionError("outer result key does not match scheduled job")
        if checkpoint is not None:
            _checkpoint_row(
                checkpoint,
                row,
                checkpoint_rows,
                checkpoint_manifest,
                cache_sha=cache_sha,
                split_sha=split_sha,
                git_commit=git_commit,
                run_id=run_id,
            )
        else:
            checkpoint_rows[key] = row

    if tuple(families) == ("integrated_3",):
        if workers == 1:
            for bundle in integrated_bundles:
                _RUNNER_FEATURE_CACHE = {}
                _RUNNER_FEATURE_CACHE_CONTEXT = id(cache["X_epochs"])
                for key, kwargs in bundle:
                    save_completed_row(key, run_outer_row(cache=cache, **kwargs))
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_runner_worker,
                initargs=(str(cache_path.resolve()),),
            ) as executor:
                pending = {
                    executor.submit(_run_outer_bundle_process, bundle): bundle
                    for bundle in integrated_bundles
                }
                for future in as_completed(pending):
                    for key, row in future.result():
                        save_completed_row(key, row)
    elif workers == 1:
        for key, kwargs in jobs:
            save_completed_row(key, run_outer_row(cache=cache, **kwargs))
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_runner_worker,
            initargs=(str(cache_path.resolve()),),
        ) as executor:
            pending = {
                executor.submit(_run_outer_row_process, kwargs): key
                for key, kwargs in jobs
            }
            for future in as_completed(pending):
                save_completed_row(pending[future], future.result())

    output_jsonl = Path(output_jsonl)
    rows = [checkpoint_rows[key] for key in sorted(checkpoint_rows, key=str)]
    _atomic_write_jsonl(output_jsonl, rows)

    report = validate_results_file(
        output_jsonl,
        validation_json,
        cache_sha256=cache_sha,
        split_manifest_sha256=split_sha,
        expected_families=tuple(families),
        require_full=require_full,
        expected_git_commit=git_commit,
        expected_run_id=run_id,
    )
    if checkpoint is not None:
        checkpoint_manifest["workers"] = workers
        checkpoint_manifest["status"] = "COMPLETE"
        checkpoint_manifest["output_jsonl"] = str(output_jsonl)
        checkpoint_manifest["validation_json"] = str(Path(validation_json))
        checkpoint_manifest["results_file_sha256"] = report["results_file_sha256"]
        _atomic_write_json(checkpoint / "manifest.json", checkpoint_manifest)
    return rows, report


def _csv_tuple(value: str, allowed):
    values = tuple(x.strip() for x in value.split(",") if x.strip())
    bad = set(values) - set(allowed)
    if bad:
        raise argparse.ArgumentTypeError(f"unsupported values: {sorted(bad)}")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leakage-controlled MI feature benchmark from a verified epoch cache.")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--cache-manifest", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--families", default=",".join(ACTIVE_FAMILIES))
    parser.add_argument("--regimes", default=",".join(REGIMES))
    parser.add_argument("--analyses", default=",".join(ANALYSES))
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--outer-number", type=int)
    parser.add_argument("--require-full", action="store_true")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    families = _csv_tuple(args.families, RUNNER_FAMILIES)
    regimes = _csv_tuple(args.regimes, REGIMES)
    analyses = _csv_tuple(args.analyses, ANALYSES)
    tasks = _csv_tuple(args.tasks, TASKS)
    models = _csv_tuple(args.models, MODELS)
    conditions = _csv_tuple(args.conditions, CONDITIONS)
    rows, report = run_benchmark(
        args.cache, args.cache_manifest, args.splits, args.output, args.validation,
        git_commit=args.git_commit, run_id=args.run_id, families=families, regimes=regimes, analyses=analyses, tasks=tasks,
        models=models, conditions=conditions, outer_number=args.outer_number,
        require_full=args.require_full, checkpoint_dir=args.checkpoint_dir, resume=args.resume,
        workers=args.workers,
    )
    print(json.dumps({"status": report["status"], "row_count": len(rows), "results_file_sha256": report["results_file_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
