"""Runner for the complete seven-family A/C benchmark.

The runner keeps one outer split together as a work unit.  It selects A once
per model, records an immutable handoff, then runs C from that exact A feature
space and model configuration.  The outer test is touched only for the final
score.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import socket
import time
import traceback

# Numerical libraries must not oversubscribe one another inside worker
# processes. The production command can still increase process workers.
for _variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_variable] = "1"
os.environ["OMP_DYNAMIC"] = "FALSE"
os.environ["MKL_DYNAMIC"] = "FALSE"

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from bci_mi_benchmark.data.epoch_cache import load_epoch_cache, validate_completed_cache_manifest
from bci_mi_benchmark.data.provenance import sha256_file
from bci_mi_benchmark.evaluation.splits import make_inner_inter, make_inner_within
from bci_mi_benchmark.evaluation.tasks import TASK_LABELS, filter_indices_for_task
from bci_mi_benchmark.models.classifiers import model_and_grid
from bci_mi_benchmark.validation.leakage_checks import FitScopeAudit, assert_disjoint

from .checkpoint import (
    ExclusiveRunLock,
    atomic_write_json,
    atomic_write_jsonl,
    sequential_backward_select_checkpointed,
)
from .config import (
    ANALYSES,
    BENCHMARK_ID,
    COMPOSITE_FAMILIES,
    CONDITIONS,
    COHERENCE_FEATURE_COUNT,
    FAMILIES,
    LEARNED_FAMILIES,
    MODELS,
    OUTER_SPLITS,
    REGIMES,
    STATIC_FAMILIES,
    TASKS,
    full_matrix_row_count,
    representation_candidates,
    validate_requested_matrix,
)
from .family_registry import build_static_views, fit_learned, integrated_static_view
from .handoff import make_a_to_c_handoff
from .static_cache import coherence_mask_definition, load_verified_static_cache
from .validation import validate_results_file, validate_row

_WORKER_CACHE = None
_WORKER_STATIC_VIEWS = None
_WORKER_STATIC_MANIFEST = None
_WORKER_FEATURE_CACHE = {}
_WORKER_CACHE_CONTEXT = None
_THREAD_LIMIT_CONTEXT = None
_COHERENCE_MASK = coherence_mask_definition()


def _jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _params_key(params: dict) -> str:
    return json.dumps(_jsonable(params), sort_keys=True, separators=(",", ":"))


def _job_digest(parts) -> str:
    encoded = json.dumps(list(parts), sort_keys=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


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


def _configure_single_threaded_numerics() -> None:
    """Keep every numerical library single-threaded inside one worker."""

    global _THREAD_LIMIT_CONTEXT
    if _THREAD_LIMIT_CONTEXT is None:
        _THREAD_LIMIT_CONTEXT = threadpool_limits(limits=1)
        _THREAD_LIMIT_CONTEXT.__enter__()


def _scaled_classifier(model, params):
    """Build the classifier equivalent to a scaled sklearn pipeline."""

    if isinstance(model, Pipeline) and "classifier" in model.named_steps:
        classifier = clone(model.named_steps["classifier"])
        classifier_params = {}
        for key, value in params.items():
            prefix = "classifier__"
            if not key.startswith(prefix):
                raise ValueError(f"unexpected pipeline parameter for scaled scoring: {key}")
            classifier_params[key[len(prefix) :]] = value
        return classifier.set_params(**classifier_params)
    return clone(model).set_params(**params)


def _score_model(
    model,
    params,
    train_X,
    train_y,
    eval_X,
    eval_y,
    subset,
    *,
    already_scaled: bool = False,
) -> float:
    subset = np.asarray(subset, dtype=int)
    fitted = (
        _scaled_classifier(model, params)
        if already_scaled
        else clone(model).set_params(**params)
    )
    fitted.fit(train_X[:, subset], train_y)
    return float(f1_score(eval_y, fitted.predict(eval_X[:, subset]), average="macro", zero_division=0))


def _scale_representation_data(rep_data: dict) -> dict:
    """Fit one scaler per allowed fold and reuse scaled columns through SBS.

    StandardScaler is feature-wise. Fitting it on the complete representation
    and then selecting columns is mathematically equivalent to fitting it on
    each candidate subset, while eliminating one scaler fit per SBS score.
    """

    scaled = {}
    for key, rows in rep_data.items():
        scaled_rows = []
        for train_local, validation_local, X_fit, X_eval, names in rows:
            scaler = StandardScaler().fit(X_fit)
            scaled_rows.append(
                (
                    np.asarray(train_local, dtype=int),
                    np.asarray(validation_local, dtype=int),
                    np.asarray(scaler.transform(X_fit)),
                    np.asarray(scaler.transform(X_eval)),
                    list(names),
                )
            )
        scaled[key] = scaled_rows
    return scaled


def _copy_fit_scope_audit(source: FitScopeAudit) -> FitScopeAudit:
    """Copy audit records when one fitted representation serves three models."""

    copied = FitScopeAudit()
    copied.records = {
        key: dict(value)
        for key, value in source.records.items()
    }
    return copied


def _macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def _choose_best(candidates: list[dict]) -> tuple[dict, int]:
    if not candidates:
        raise ValueError("no A candidates were evaluated")
    best = max(float(item["selection_score"]) for item in candidates)
    tied = [
        item for item in candidates
        if np.isclose(float(item["selection_score"]), best, rtol=0, atol=1e-12)
    ]
    return tied[0], len(tied)


def _static_view(family: str, global_indices: np.ndarray):
    if family not in _WORKER_STATIC_VIEWS:
        raise KeyError(family)
    matrix, names = _WORKER_STATIC_VIEWS[family]
    return np.asarray(matrix)[global_indices], list(names)


def _integrated_static_blocks(
    global_indices: np.ndarray,
) -> dict[str, tuple[np.ndarray, list[str]]]:
    """Return the deterministic integrated blocks in their frozen order."""

    return {
        family: _static_view(family, np.asarray(global_indices, dtype=int))
        for family in ("sensorimotor_bp", "legacy_bp", "coherence", "hfd", "kfd")
    }


def _combine_integrated_features(
    *,
    static_fit_blocks: dict[str, tuple[np.ndarray, list[str]]],
    static_eval_blocks: dict[str, tuple[np.ndarray, list[str]]],
    csp_fit: np.ndarray,
    csp_eval: np.ndarray,
    csp_names: list[str],
    fbcsp_fit: np.ndarray,
    fbcsp_eval: np.ndarray,
    fbcsp_names: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Concatenate integrated_7 blocks with an explicit stable name order."""

    ordered_families = ("sensorimotor_bp", "legacy_bp", "coherence", "hfd", "kfd")
    fit_parts = [static_fit_blocks["sensorimotor_bp"][0], csp_fit, fbcsp_fit]
    eval_parts = [static_eval_blocks["sensorimotor_bp"][0], csp_eval, fbcsp_eval]
    names = [
        *(
            f"sensorimotor_bp::{name}"
            for name in static_fit_blocks["sensorimotor_bp"][1]
        ),
        *(f"csp::{name}" for name in csp_names),
        *(f"fbcsp::{name}" for name in fbcsp_names),
    ]
    for family in ordered_families[1:]:
        fit_matrix, family_names = static_fit_blocks[family]
        eval_matrix, eval_names = static_eval_blocks[family]
        if list(family_names) != list(eval_names):
            raise AssertionError(f"integrated static feature order changed for {family}")
        fit_parts.append(fit_matrix)
        eval_parts.append(eval_matrix)
        names.extend(f"{family}::{name}" for name in family_names)
    return np.column_stack(fit_parts), np.column_stack(eval_parts), names


def _fit_integrated_scope(
    *,
    params: dict,
    X_outer: np.ndarray,
    y_outer: np.ndarray,
    fit_local_indices: np.ndarray,
    eval_local_indices: np.ndarray,
    global_indices: np.ndarray,
    sfreq: float,
    channel_names,
    audit: FitScopeAudit,
    phase: str,
    outer_train_global: np.ndarray,
    outer_test_global: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Fit the learned integrated blocks inside one exact allowed scope."""

    fit_local_indices = np.asarray(fit_local_indices, dtype=int)
    eval_local_indices = np.asarray(eval_local_indices, dtype=int)
    static_all = _integrated_static_blocks(global_indices)
    static_fit = {
        family: (matrix[fit_local_indices], list(names))
        for family, (matrix, names) in static_all.items()
    }
    static_eval = {
        family: (matrix[eval_local_indices], list(names))
        for family, (matrix, names) in static_all.items()
    }
    csp_fit, csp_eval, csp_names = _fit_learned_scope(
        family="csp",
        rep_params={"n_components": int(params["csp_n_components"])},
        X_outer=X_outer,
        y_outer=y_outer,
        fit_local_indices=fit_local_indices,
        eval_local_indices=eval_local_indices,
        global_indices=global_indices,
        sfreq=sfreq,
        channel_names=channel_names,
        audit=audit,
        phase=phase,
        outer_train_global=outer_train_global,
        outer_test_global=outer_test_global,
    )
    fbcsp_fit, fbcsp_eval, fbcsp_names = _fit_learned_scope(
        family="fbcsp",
        rep_params={"n_components": int(params["fbcsp_n_components"])},
        X_outer=X_outer,
        y_outer=y_outer,
        fit_local_indices=fit_local_indices,
        eval_local_indices=eval_local_indices,
        global_indices=global_indices,
        sfreq=sfreq,
        channel_names=channel_names,
        audit=audit,
        phase=phase,
        outer_train_global=outer_train_global,
        outer_test_global=outer_test_global,
    )
    return _combine_integrated_features(
        static_fit_blocks=static_fit,
        static_eval_blocks=static_eval,
        csp_fit=csp_fit,
        csp_eval=csp_eval,
        csp_names=csp_names,
        fbcsp_fit=fbcsp_fit,
        fbcsp_eval=fbcsp_eval,
        fbcsp_names=fbcsp_names,
    )


def _build_integrated_strict_representation_data(
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    global_indices: np.ndarray,
    inner_splits,
    sfreq: float,
    channel_names,
    audit: FitScopeAudit,
    outer_test_global: np.ndarray,
) -> dict:
    data = {_params_key(params): [] for params in representation_candidates("integrated_7")}
    for train_local, validation_local, _meta in inner_splits:
        for params in representation_candidates("integrated_7"):
            X_fit, X_val, names = _fit_integrated_scope(
                params=params,
                X_outer=X_train,
                y_outer=y_train,
                fit_local_indices=train_local,
                eval_local_indices=validation_local,
                global_indices=global_indices,
                sfreq=sfreq,
                channel_names=channel_names,
                audit=audit,
                phase="inner_selection",
                outer_train_global=global_indices,
                outer_test_global=outer_test_global,
            )
            data[_params_key(params)].append(
                (
                    np.asarray(train_local, dtype=int),
                    np.asarray(validation_local, dtype=int),
                    X_fit,
                    X_val,
                    list(names),
                )
            )
    return data


def _build_integrated_relaxed_representation_data(
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    global_indices: np.ndarray,
    sfreq: float,
    channel_names,
    audit: FitScopeAudit,
    outer_test_global: np.ndarray,
) -> dict:
    all_local = np.arange(len(X_train), dtype=int)
    data = {}
    for params in representation_candidates("integrated_7"):
        X_fit, X_eval, names = _fit_integrated_scope(
            params=params,
            X_outer=X_train,
            y_outer=y_train,
            fit_local_indices=all_local,
            eval_local_indices=all_local,
            global_indices=global_indices,
            sfreq=sfreq,
            channel_names=channel_names,
            audit=audit,
            phase="relaxed_selection",
            outer_train_global=global_indices,
            outer_test_global=outer_test_global,
        )
        data[_params_key(params)] = [
            (all_local, all_local, X_fit, X_eval, list(names))
        ]
    return data


def _fit_learned_scope(
    *,
    family: str,
    rep_params: dict,
    X_outer: np.ndarray,
    y_outer: np.ndarray,
    fit_local_indices: np.ndarray,
    eval_local_indices: np.ndarray,
    global_indices: np.ndarray,
    sfreq: float,
    channel_names,
    audit: FitScopeAudit,
    phase: str,
    outer_train_global: np.ndarray,
    outer_test_global: np.ndarray,
):
    """Fit learned features using local indices and cache only exact scopes."""

    global _WORKER_FEATURE_CACHE
    fit_local_indices = np.asarray(fit_local_indices, dtype=int)
    eval_local_indices = np.asarray(eval_local_indices, dtype=int)
    fit_global = np.asarray(global_indices, dtype=int)[fit_local_indices]
    eval_global = np.asarray(global_indices, dtype=int)[eval_local_indices]
    audit.record(phase, fit_global, outer_train_global, outer_test_global)
    cache_key = (
        family,
        phase,
        tuple(map(int, fit_global.tolist())),
        tuple(map(int, eval_global.tolist())),
        _params_key(rep_params),
    )
    if cache_key in _WORKER_FEATURE_CACHE:
        cached = _WORKER_FEATURE_CACHE[cache_key]
        return cached[0], cached[1], list(cached[2])
    _, X_fit_features, X_eval_features, names = fit_learned(
        family,
        rep_params,
        X_outer[fit_local_indices],
        y_outer[fit_local_indices],
        X_outer[eval_local_indices],
        sfreq,
        channel_names,
    )
    _WORKER_FEATURE_CACHE[cache_key] = (
        np.asarray(X_fit_features),
        np.asarray(X_eval_features),
        tuple(names),
    )
    return np.asarray(X_fit_features), np.asarray(X_eval_features), list(names)


def _fit_outer_learned(
    *,
    family: str,
    rep_params: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    sfreq: float,
    channel_names,
    train_global: np.ndarray,
    test_global: np.ndarray,
    audit: FitScopeAudit,
):
    global _WORKER_FEATURE_CACHE
    audit.record("outer_refit", train_global, train_global, test_global)
    cache_key = (
        family,
        "outer_refit",
        tuple(map(int, np.asarray(train_global, dtype=int).tolist())),
        tuple(map(int, np.asarray(test_global, dtype=int).tolist())),
        _params_key(rep_params),
    )
    if cache_key in _WORKER_FEATURE_CACHE:
        cached = _WORKER_FEATURE_CACHE[cache_key]
        return cached[0], cached[1], list(cached[2])
    _, X_fit_features, X_test_features, names = fit_learned(
        family, rep_params, X_train, y_train, X_test, sfreq, channel_names
    )
    _WORKER_FEATURE_CACHE[cache_key] = (
        np.asarray(X_fit_features),
        np.asarray(X_test_features),
        tuple(names),
    )
    return np.asarray(X_fit_features), np.asarray(X_test_features), list(names)


def _fit_outer_integrated(
    *,
    rep_params: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    train_global: np.ndarray,
    test_global: np.ndarray,
    sfreq: float,
    channel_names,
    audit: FitScopeAudit,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Refit the selected integrated representation on outer training only."""

    static_train = _integrated_static_blocks(train_global)
    static_test = _integrated_static_blocks(test_global)
    csp_train, csp_test, csp_names = _fit_outer_learned(
        family="csp",
        rep_params={"n_components": int(rep_params["csp_n_components"])},
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        sfreq=sfreq,
        channel_names=channel_names,
        train_global=train_global,
        test_global=test_global,
        audit=audit,
    )
    fbcsp_train, fbcsp_test, fbcsp_names = _fit_outer_learned(
        family="fbcsp",
        rep_params={"n_components": int(rep_params["fbcsp_n_components"])},
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        sfreq=sfreq,
        channel_names=channel_names,
        train_global=train_global,
        test_global=test_global,
        audit=audit,
    )
    return _combine_integrated_features(
        static_fit_blocks=static_train,
        static_eval_blocks=static_test,
        csp_fit=csp_train,
        csp_eval=csp_test,
        csp_names=csp_names,
        fbcsp_fit=fbcsp_train,
        fbcsp_eval=fbcsp_test,
        fbcsp_names=fbcsp_names,
    )


def _make_inner_rows(
    *,
    analysis: str,
    split_row: dict,
    outer_train: np.ndarray,
    y_train: np.ndarray,
    subjects_train: np.ndarray,
):
    if analysis == "inter_subject":
        inner_splits = make_inner_inter(subjects_train)
    else:
        inner_splits = make_inner_within(
            y_train,
            int(split_row["subject"]),
            int(split_row["outer_fold"]),
        )
    rows = []
    for train_local, validation_local, meta in inner_splits:
        rows.append({
            **meta,
            "train_indices": outer_train[np.asarray(train_local, dtype=int)].tolist(),
            "validation_indices": outer_train[np.asarray(validation_local, dtype=int)].tolist(),
        })
    return inner_splits, rows


def _build_strict_representation_data(
    *,
    family: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    global_indices: np.ndarray,
    inner_splits,
    sfreq: float,
    channel_names,
    audit: FitScopeAudit,
    outer_test_global: np.ndarray,
):
    data = {}
    if family in COMPOSITE_FAMILIES:
        return _build_integrated_strict_representation_data(
            X_train=X_train,
            y_train=y_train,
            global_indices=global_indices,
            inner_splits=inner_splits,
            sfreq=sfreq,
            channel_names=channel_names,
            audit=audit,
            outer_test_global=outer_test_global,
        )
    if family in STATIC_FAMILIES:
        X_full, names = _static_view(family, global_indices)
        for rep_params in representation_candidates(family):
            key = _params_key(rep_params)
            data[key] = [
                (
                    np.asarray(train_local, dtype=int),
                    np.asarray(validation_local, dtype=int),
                    X_full[np.asarray(train_local, dtype=int)],
                    X_full[np.asarray(validation_local, dtype=int)],
                    list(names),
                )
                for train_local, validation_local, _ in inner_splits
            ]
        return data

    for rep_params in representation_candidates(family):
        key = _params_key(rep_params)
        rows = []
        for train_local, validation_local, _ in inner_splits:
            X_fit, X_val, names = _fit_learned_scope(
                family=family,
                rep_params=rep_params,
                X_outer=X_train,
                y_outer=y_train,
                fit_local_indices=train_local,
                eval_local_indices=validation_local,
                global_indices=global_indices,
                sfreq=sfreq,
                channel_names=channel_names,
                audit=audit,
                phase="inner_selection",
                outer_train_global=global_indices,
                outer_test_global=outer_test_global,
            )
            rows.append(
                (
                    np.asarray(train_local, dtype=int),
                    np.asarray(validation_local, dtype=int),
                    X_fit,
                    X_val,
                    list(names),
                )
            )
        data[key] = rows
    return data


def _build_relaxed_representation_data(
    *,
    family: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    global_indices: np.ndarray,
    sfreq: float,
    channel_names,
    audit: FitScopeAudit,
    outer_test_global: np.ndarray,
):
    data = {}
    if family in COMPOSITE_FAMILIES:
        return _build_integrated_relaxed_representation_data(
            X_train=X_train,
            y_train=y_train,
            global_indices=global_indices,
            sfreq=sfreq,
            channel_names=channel_names,
            audit=audit,
            outer_test_global=outer_test_global,
        )
    if family in STATIC_FAMILIES:
        X_full, names = _static_view(family, global_indices)
        for rep_params in representation_candidates(family):
            data[_params_key(rep_params)] = [
                (
                    np.arange(len(X_train), dtype=int),
                    np.arange(len(X_train), dtype=int),
                    X_full,
                    X_full,
                    list(names),
                )
            ]
        return data

    all_local = np.arange(len(X_train), dtype=int)
    for rep_params in representation_candidates(family):
        X_fit, X_eval, names = _fit_learned_scope(
            family=family,
            rep_params=rep_params,
            X_outer=X_train,
            y_outer=y_train,
            fit_local_indices=all_local,
            eval_local_indices=all_local,
            global_indices=global_indices,
            sfreq=sfreq,
            channel_names=channel_names,
            audit=audit,
            phase="relaxed_selection",
            outer_train_global=global_indices,
            outer_test_global=outer_test_global,
        )
        data[_params_key(rep_params)] = [
            (all_local, all_local, X_fit, X_eval, list(names))
        ]
    return data


def _prepare_representation_data(
    *,
    family: str,
    regime: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    global_indices: np.ndarray,
    inner_splits,
    sfreq: float,
    channel_names,
    audit: FitScopeAudit,
    outer_test_global: np.ndarray,
) -> dict:
    """Build and scale one representation grid once per outer bundle."""

    if regime == "strict_nested":
        raw = _build_strict_representation_data(
            family=family,
            X_train=X_train,
            y_train=y_train,
            global_indices=global_indices,
            inner_splits=inner_splits,
            sfreq=sfreq,
            channel_names=channel_names,
            audit=audit,
            outer_test_global=outer_test_global,
        )
    else:
        raw = _build_relaxed_representation_data(
            family=family,
            X_train=X_train,
            y_train=y_train,
            global_indices=global_indices,
            sfreq=sfreq,
            channel_names=channel_names,
            audit=audit,
            outer_test_global=outer_test_global,
        )
    return _scale_representation_data(raw)


def _select_a(
    *,
    family: str,
    model_name: str,
    regime: str,
    analysis: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    global_indices: np.ndarray,
    subjects_train: np.ndarray,
    inner_splits,
    sfreq: float,
    channel_names,
    audit: FitScopeAudit,
    outer_test_global: np.ndarray,
    prepared_rep_data: dict | None = None,
):
    model, grid = model_and_grid(model_name)
    model_candidates = list(ParameterGrid(grid))
    if prepared_rep_data is None:
        rep_data = _prepare_representation_data(
            family=family,
            regime=regime,
            X_train=X_train,
            y_train=y_train,
            global_indices=global_indices,
            inner_splits=inner_splits,
            sfreq=sfreq,
            channel_names=channel_names,
            audit=audit,
            outer_test_global=outer_test_global,
        )
    else:
        rep_data = prepared_rep_data
    candidates = []
    for rep_params in representation_candidates(family):
        rows = rep_data[_params_key(rep_params)]
        names = list(rows[0][4])
        full_subset = list(range(len(names)))
        for model_params in model_candidates:
            scores = [
                _score_model(
                    model,
                    model_params,
                    X_fit,
                    y_train[train_local],
                    X_eval,
                    y_train[validation_local],
                    full_subset,
                    already_scaled=True,
                )
                for train_local, validation_local, X_fit, X_eval, _ in rows
            ]
            candidates.append({
                "representation_params": _jsonable(rep_params),
                "model_params": _jsonable(model_params),
                "selection_score": float(np.mean(scores)),
                "selected_feature_count": len(full_subset),
                "feature_name_order_sha256": _feature_name_order_sha256(names),
                "selection_mode": "inner_macro_f1" if regime == "strict_nested" else "outer_training_resubstitution_macro_f1",
            })

    chosen, tie_count = _choose_best(candidates)
    chosen = {
        **chosen,
        "feature_names": names_for_key(rep_data, _params_key(chosen["representation_params"])),
        "selected_feature_indices": list(range(int(chosen["selected_feature_count"]))),
    }
    return chosen, tie_count, candidates, rep_data


def names_for_key(rep_data: dict, key: str) -> list[str]:
    try:
        return list(rep_data[key][0][4])
    except KeyError as exc:
        raise AssertionError(f"selected representation data missing: {key}") from exc


def _feature_name_order_sha256(names) -> str:
    payload = ("\n".join(map(str, names)) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _selection_score_for_subset(model, model_params, rows, y_train, subset) -> float:
    scores = [
        _score_model(
            model,
            model_params,
            X_fit,
            y_train[train_local],
            X_eval,
            y_train[validation_local],
            subset,
            already_scaled=True,
        )
        for train_local, validation_local, X_fit, X_eval, _ in rows
    ]
    return float(np.mean(scores))


def _run_c_sbs(
    *,
    family: str,
    regime: str,
    analysis: str,
    task: str,
    model_name: str,
    split_row: dict,
    chosen_a: dict,
    rep_data: dict,
    y_train: np.ndarray,
    outer_train: np.ndarray,
    outer_test: np.ndarray,
    checkpoint_dir: Path | None,
):
    model, _ = model_and_grid(model_name)
    rep_key = _params_key(chosen_a["representation_params"])
    rows = rep_data[rep_key]
    feature_count = len(rows[0][4])
    score_cache = {
        tuple(range(feature_count)): float(chosen_a["selection_score"]),
    }

    def score_subset(subset):
        key = tuple(map(int, subset))
        if key not in score_cache:
            score_cache[key] = _selection_score_for_subset(
                model, chosen_a["model_params"], rows, y_train, list(key)
            )
        return score_cache[key]

    checkpoint_path = None
    if checkpoint_dir is not None:
        digest = _job_digest((
            family,
            regime,
            analysis,
            task,
            model_name,
            "C",
            str(split_row["outer_fold"]),
            int(split_row["subject"]),
            chosen_a["a_to_c_handoff_id"],
        ))
        checkpoint_path = checkpoint_dir / "sbs" / f"{digest}.json"
    metadata = {
        "family": family,
        "regime": regime,
        "analysis": analysis,
        "task": task,
        "model": model_name,
        "condition": "C",
        "outer_fold": split_row["outer_fold"],
        "subject": int(split_row["subject"]),
        "handoff_id": chosen_a["a_to_c_handoff_id"],
        "feature_count": feature_count,
    }
    return sequential_backward_select_checkpointed(
        feature_count,
        score_subset,
        checkpoint_path=checkpoint_path,
        metadata=metadata,
    ), checkpoint_path


def _outer_feature_matrix(
    *,
    family: str,
    rep_params: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    outer_train: np.ndarray,
    outer_test: np.ndarray,
    sfreq: float,
    channel_names,
    audit: FitScopeAudit,
):
    if family in COMPOSITE_FAMILIES:
        return _fit_outer_integrated(
            rep_params=rep_params,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            train_global=outer_train,
            test_global=outer_test,
            sfreq=sfreq,
            channel_names=channel_names,
            audit=audit,
        )
    if family in STATIC_FAMILIES:
        train_features, names = _static_view(family, outer_train)
        test_features, test_names = _static_view(family, outer_test)
        if names != test_names:
            raise AssertionError("static feature order changed between train and test")
        return train_features, test_features, names
    return _fit_outer_learned(
        family=family,
        rep_params=rep_params,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        sfreq=sfreq,
        channel_names=channel_names,
        train_global=outer_train,
        test_global=outer_test,
        audit=audit,
    )


def _build_result_row(
    *,
    run_id: str,
    git_commit: str,
    cache_sha: str,
    split_sha: str,
    split_row: dict,
    family: str,
    regime: str,
    analysis: str,
    task: str,
    model_name: str,
    condition: str,
    outer_train: np.ndarray,
    outer_test: np.ndarray,
    inner_rows: list[dict],
    selection_source: str,
    configuration_tie_count: int,
    selection_candidates: list[dict],
    chosen_a: dict,
    selected_indices: list[int],
    sbs: dict | None,
    handoff: dict,
    feature_names: list[str],
    X_train_features: np.ndarray,
    X_test_features: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    model,
    audit: FitScopeAudit,
) -> dict:
    fitted = clone(model).set_params(**chosen_a["model_params"])
    fitted.fit(X_train_features[:, selected_indices], y_train)
    prediction = fitted.predict(X_test_features[:, selected_indices]).astype(int)
    labels = list(TASK_LABELS[task])
    c_matrix = confusion_matrix(y_test, prediction, labels=labels).tolist()
    row = {
        "schema_version": 1,
        "benchmark_id": BENCHMARK_ID,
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
        "cache_file_sha256": cache_sha,
        "split_manifest_sha256": split_sha,
        "coherence_mask_sha256": _COHERENCE_MASK["mask_sha256"],
        "coherence_channels": list(_COHERENCE_MASK["channels"]),
        "coherence_feature_count": int(COHERENCE_FEATURE_COUNT),
        "train_indices": outer_train.tolist(),
        "test_indices": outer_test.tolist(),
        "n_train": int(len(outer_train)),
        "n_test": int(len(outer_test)),
        "inner_splits": inner_rows,
        "selection_score_source": selection_source,
        "selection_score": float(sbs["best_score"] if condition == "C" else chosen_a["selection_score"]),
        "configuration_tie_count": int(configuration_tie_count if condition == "A" else 1),
        "configuration_tie_rule": "stable configured representation/model-grid order; C inherits A",
        "selection_candidates": selection_candidates,
        "representation_params": _jsonable(chosen_a["representation_params"]),
        "representation_feature_count": int(len(feature_names)),
        "feature_name_order_sha256": _feature_name_order_sha256(feature_names),
        "model_params": _jsonable(chosen_a["model_params"]),
        "selected_feature_indices": list(map(int, selected_indices)),
        "selected_feature_count": int(len(selected_indices)),
        "sbs": sbs,
        "a_to_c_handoff": handoff,
        "fit_scope_records": audit.as_list(),
        "y_true": y_test.tolist(),
        "y_pred": prediction.tolist(),
        "accuracy": float(accuracy_score(y_test, prediction)),
        "macro_f1": _macro_f1(y_test, prediction),
        "confusion_labels": labels,
        "confusion_matrix": c_matrix,
        "relaxed_selection_saturated": bool(
            regime == "relaxed"
            and float(sbs["best_score"] if condition == "C" else chosen_a["selection_score"])
            >= 1.0 - 1e-12
        ),
    }
    return row


def _run_outer_bundle(
    *,
    cache: dict[str, np.ndarray],
    split_row: dict,
    split_sha: str,
    cache_sha: str,
    static_manifest_sha: str,
    family: str,
    regime: str,
    analysis: str,
    task: str,
    models: tuple[str, ...],
    conditions: tuple[str, ...],
    git_commit: str,
    run_id: str,
    checkpoint_dir: str | None,
    completed_keys: set[tuple],
) -> list[dict]:
    X_all = cache["X_epochs"]
    y_all = cache["y"].astype(int)
    subjects_all = cache["subjects"].astype(int)
    sfreq = float(cache["sfreq"][0])
    channel_names = tuple(cache["channel_names"].astype(str).tolist())
    outer_train = filter_indices_for_task(
        np.asarray(split_row["train_indices"], dtype=int), y_all, task
    )
    outer_test = filter_indices_for_task(
        np.asarray(split_row["test_indices"], dtype=int), y_all, task
    )
    assert_disjoint(outer_train, outer_test)
    X_train = X_all[outer_train]
    y_train = y_all[outer_train]
    subjects_train = subjects_all[outer_train]
    X_test = X_all[outer_test]
    y_test = y_all[outer_test]
    if regime == "strict_nested":
        inner_splits, inner_rows = _make_inner_rows(
            analysis=analysis,
            split_row=split_row,
            outer_train=outer_train,
            y_train=y_train,
            subjects_train=subjects_train,
        )
        selection_source = "inner_macro_f1"
    else:
        inner_splits, inner_rows = [], []
        selection_source = "outer_training_resubstitution_macro_f1"

    shared_audit = FitScopeAudit()
    prepared_rep_data = _prepare_representation_data(
        family=family,
        regime=regime,
        X_train=X_train,
        y_train=y_train,
        global_indices=outer_train,
        inner_splits=inner_splits,
        sfreq=sfreq,
        channel_names=channel_names,
        audit=shared_audit,
        outer_test_global=outer_test,
    )
    output_rows = []
    for model_name in models:
        keys_for_model = {
            (
                family,
                regime,
                analysis,
                task,
                model_name,
                condition,
                str(split_row["outer_fold"]),
                int(split_row["subject"]),
            )
            for condition in conditions
        }
        if keys_for_model <= completed_keys:
            continue
        audit = _copy_fit_scope_audit(shared_audit)
        chosen_a, config_tie_count, a_candidates, rep_data = _select_a(
            family=family,
            model_name=model_name,
            regime=regime,
            analysis=analysis,
            X_train=X_train,
            y_train=y_train,
            global_indices=outer_train,
            subjects_train=subjects_train,
            inner_splits=inner_splits,
            sfreq=sfreq,
            channel_names=channel_names,
            audit=audit,
            outer_test_global=outer_test,
            prepared_rep_data=prepared_rep_data,
        )
        feature_names = list(chosen_a["feature_names"])
        feature_matrix_key = (
            f"static:{static_manifest_sha}:{family}"
            if family in STATIC_FAMILIES
            else (
                f"learned:{family}:{_params_key(chosen_a['representation_params'])}:"
                f"outer-train:{_job_digest(outer_train.tolist())}"
            )
        )
        handoff = make_a_to_c_handoff(
            family=family,
            regime=regime,
            analysis=analysis,
            task=task,
            model=model_name,
            subject=int(split_row["subject"]),
            outer_fold=split_row["outer_fold"],
            representation_params=chosen_a["representation_params"],
            model_params=chosen_a["model_params"],
            feature_names=feature_names,
            feature_matrix_key=feature_matrix_key,
            selection_score=chosen_a["selection_score"],
            selection_score_source=selection_source,
            outer_train_indices=outer_train,
            outer_test_indices=outer_test,
        )
        chosen_a = {**chosen_a, "a_to_c_handoff_id": handoff["handoff_id"]}
        c_sbs = None
        c_sbs_path = None
        if "C" in conditions:
            c_sbs, c_sbs_path = _run_c_sbs(
                family=family,
                regime=regime,
                analysis=analysis,
                task=task,
                model_name=model_name,
                split_row=split_row,
                chosen_a=chosen_a,
                rep_data=rep_data,
                y_train=y_train,
                outer_train=outer_train,
                outer_test=outer_test,
                checkpoint_dir=Path(checkpoint_dir) if checkpoint_dir else None,
            )

        # Only after A and C selection are frozen do we fit the final
        # representation on all outer-training samples and touch outer test.
        model, _ = model_and_grid(model_name)
        X_train_features, X_test_features, final_names = _outer_feature_matrix(
            family=family,
            rep_params=chosen_a["representation_params"],
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            outer_train=outer_train,
            outer_test=outer_test,
            sfreq=sfreq,
            channel_names=channel_names,
            audit=audit,
        )
        if final_names != feature_names:
            raise AssertionError("A feature space changed between selection and outer refit")

        for condition in conditions:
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
            if key in completed_keys:
                continue
            if condition == "A":
                selected = list(range(len(feature_names)))
                sbs = None
                candidates = a_candidates
                tie_count = config_tie_count
            else:
                selected = list(map(int, c_sbs["best_subset"]))
                sbs = c_sbs
                candidates = [{
                    "representation_params": _jsonable(chosen_a["representation_params"]),
                    "model_params": _jsonable(chosen_a["model_params"]),
                    "selection_score": float(c_sbs["best_score"]),
                    "selected_feature_count": len(selected),
                    "feature_name_order_sha256": _feature_name_order_sha256(feature_names),
                    "selection_mode": "A_handoff_then_SBS",
                }]
                tie_count = 1
            row = _build_result_row(
                run_id=run_id,
                git_commit=git_commit,
                cache_sha=cache_sha,
                split_sha=split_sha,
                split_row=split_row,
                family=family,
                regime=regime,
                analysis=analysis,
                task=task,
                model_name=model_name,
                condition=condition,
                outer_train=outer_train,
                outer_test=outer_test,
                inner_rows=inner_rows,
                selection_source=selection_source,
                configuration_tie_count=tie_count,
                selection_candidates=candidates,
                chosen_a=chosen_a,
                selected_indices=selected,
                sbs=sbs,
                handoff=handoff,
                feature_names=feature_names,
                X_train_features=X_train_features,
                X_test_features=X_test_features,
                y_train=y_train,
                y_test=y_test,
                model=model,
                audit=audit,
            )
            if c_sbs_path is not None and condition == "C":
                row["sbs_checkpoint_path"] = str(c_sbs_path)
            output_rows.append(row)
    return output_rows


def _init_worker(cache_path: str, static_path: str, static_manifest_path: str, epoch_manifest_path: str):
    global _WORKER_CACHE, _WORKER_STATIC_VIEWS, _WORKER_STATIC_MANIFEST, _WORKER_FEATURE_CACHE, _WORKER_CACHE_CONTEXT
    _configure_single_threaded_numerics()
    import mne
    mne.set_log_level("ERROR")
    _WORKER_CACHE = load_epoch_cache(cache_path)
    static_arrays, _WORKER_STATIC_MANIFEST = load_verified_static_cache(
        static_path, static_manifest_path, cache_path, epoch_manifest_path
    )
    _WORKER_STATIC_VIEWS = build_static_views(_WORKER_CACHE, static_arrays)
    _WORKER_FEATURE_CACHE = {}
    _WORKER_CACHE_CONTEXT = id(_WORKER_CACHE["X_epochs"])


def _run_bundle_process(kwargs):
    if _WORKER_CACHE is None or _WORKER_STATIC_VIEWS is None:
        raise RuntimeError("seven-family worker was not initialized")
    _WORKER_FEATURE_CACHE.clear()
    return _run_outer_bundle(cache=_WORKER_CACHE, **kwargs)


def _initialize_local(cache_path, static_path, static_manifest_path, epoch_manifest_path):
    global _WORKER_CACHE, _WORKER_STATIC_VIEWS, _WORKER_STATIC_MANIFEST, _WORKER_FEATURE_CACHE, _WORKER_CACHE_CONTEXT
    _configure_single_threaded_numerics()
    _WORKER_CACHE = load_epoch_cache(cache_path)
    _WORKER_STATIC_VIEWS, _WORKER_STATIC_MANIFEST = None, None
    static_arrays, _WORKER_STATIC_MANIFEST = load_verified_static_cache(
        static_path, static_manifest_path, cache_path, epoch_manifest_path
    )
    _WORKER_STATIC_VIEWS = build_static_views(_WORKER_CACHE, static_arrays)
    _WORKER_FEATURE_CACHE = {}
    _WORKER_CACHE_CONTEXT = id(_WORKER_CACHE["X_epochs"])


def _load_split_manifest(path: str | Path, cache_sha: str) -> tuple[dict, str]:
    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("cache_file_sha256") != cache_sha:
        raise ValueError("split manifest is bound to a different epoch cache")
    if manifest.get("outer_seed") != 42:
        raise ValueError("split manifest outer seed must be 42")
    return manifest, sha256_file(path)


def _checkpoint_config(*, families, regimes, analyses, tasks, models, conditions, outer_number, require_full, workers, static_manifest_sha):
    return {
        "families": list(families),
        "regimes": list(regimes),
        "analyses": list(analyses),
        "tasks": list(tasks),
        "models": list(models),
        "conditions": list(conditions),
        "outer_number": outer_number,
        "require_full": bool(require_full),
        "workers": int(workers),
        "static_manifest_sha256": static_manifest_sha,
        "benchmark_id": BENCHMARK_ID,
        "coherence_mask_sha256": _COHERENCE_MASK["mask_sha256"],
        "coherence_feature_count": COHERENCE_FEATURE_COUNT,
        "parallel_mode": {
            "process_workers": int(workers),
            "blas_threads_per_worker": 1,
            "sklearn_nested_parallelism": False,
            "gpu_scientific_compute": False,
        },
        "sbs_contract": "full_trajectory_to_one;C_inherits_A_representation_and_model",
    }


def _load_checkpoint(checkpoint_dir: Path, *, cache_sha: str, split_sha: str, static_manifest_sha: str, git_commit: str, run_id: str, config: dict, resume: bool):
    manifest_path = checkpoint_dir / "manifest.json"
    rows_dir = checkpoint_dir / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    expected = {
        "schema_version": 1,
        "cache_file_sha256": cache_sha,
        "split_manifest_sha256": split_sha,
        "static_cache_manifest_sha256": static_manifest_sha,
        "git_commit": git_commit,
        "run_id": run_id,
        "config": config,
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not resume:
            raise ValueError("checkpoint exists; pass --resume for the same run")
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise ValueError(f"checkpoint provenance/config mismatch for {key}")
    else:
        manifest = {
            **expected,
            "status": "IN_PROGRESS",
            "completed_row_count": 0,
            "expected_row_count": full_matrix_row_count(
                families=config["families"],
                regimes=config["regimes"],
                analyses=config["analyses"],
                tasks=config["tasks"],
                models=config["models"],
                conditions=config["conditions"],
            ),
            "completed_row_keys": [],
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        atomic_write_json(manifest_path, manifest)
    rows = {}
    for row_path in sorted(rows_dir.glob("*.json")):
        row = json.loads(row_path.read_text(encoding="utf-8"))
        validate_row(row)
        key = _row_key(row)
        expected_filename = f"{_job_digest(key)}.json"
        if row_path.name != expected_filename:
            raise ValueError(f"checkpoint row filename/key mismatch: {row_path.name}")
        if key in rows:
            raise ValueError(f"duplicate checkpoint row {key}")
        rows[key] = row
    manifest["completed_row_count"] = len(rows)
    manifest["completed_row_keys"] = [list(key) for key in sorted(rows, key=str)]
    manifest["last_progress_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_write_json(manifest_path, manifest)
    return rows, manifest


def _checkpoint_row(checkpoint_dir: Path, row: dict, rows: dict, manifest: dict):
    validate_row(row)
    key = _row_key(row)
    row_path = checkpoint_dir / "rows" / f"{_job_digest(key)}.json"
    atomic_write_json(row_path, row)
    rows[key] = row
    manifest["completed_row_count"] = len(rows)
    manifest["completed_row_keys"] = [list(item) for item in sorted(rows, key=str)]
    manifest["last_completed_key"] = list(key)
    manifest["last_progress_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_write_json(checkpoint_dir / "manifest.json", manifest)


def _cost_gate(preflight_report_path: str | Path | None, allow_infeasible: bool):
    if preflight_report_path is None:
        if allow_infeasible:
            return None
        raise RuntimeError("production run requires a completed cost preflight report")
    report = json.loads(Path(preflight_report_path).read_text(encoding="utf-8"))
    if report.get("production_allowed") is not True and not allow_infeasible:
        raise RuntimeError(
            "cost gate refused production launch; inspect preflight and explicitly resolve the exact SBS cost"
        )
    return report


def run_benchmark(
    cache_path: str | Path,
    cache_manifest_path: str | Path,
    split_manifest_path: str | Path,
    static_cache_path: str | Path,
    static_cache_manifest_path: str | Path,
    output_jsonl: str | Path,
    validation_json: str | Path,
    *,
    git_commit: str,
    run_id: str,
    families=FAMILIES,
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
    preflight_report: str | Path | None = None,
    allow_infeasible_exact_sbs: bool = False,
):
    validate_requested_matrix(
        families=families,
        regimes=regimes,
        analyses=analyses,
        tasks=tasks,
        models=models,
        conditions=conditions,
    )
    if int(workers) < 1:
        raise ValueError("workers must be at least one")
    workers = int(workers)
    if require_full and tuple(families) != FAMILIES:
        raise ValueError("full production requires exactly the configured families")
    if require_full and (tuple(regimes), tuple(analyses), tuple(tasks), tuple(models), tuple(conditions)) != (
        REGIMES, ANALYSES, TASKS, MODELS, CONDITIONS
    ):
        raise ValueError("full production requires the complete A/C matrix")
    if require_full:
        _cost_gate(preflight_report, allow_infeasible_exact_sbs)
    cache_path = Path(cache_path)
    output_jsonl = Path(output_jsonl)
    validation_json = Path(validation_json)
    static_cache_path = Path(static_cache_path)
    static_cache_manifest_path = Path(static_cache_manifest_path)
    cache_sha = sha256_file(cache_path)
    validate_completed_cache_manifest(cache_path, cache_manifest_path)
    cache = load_epoch_cache(cache_path)
    split_manifest, split_sha = _load_split_manifest(split_manifest_path, cache_sha)
    static_manifest_sha = sha256_file(static_cache_manifest_path)
    # Validate before spawning workers and bind all rows to the same static cache.
    static_arrays, static_manifest = load_verified_static_cache(
        static_cache_path,
        static_cache_manifest_path,
        cache_path,
        cache_manifest_path,
    )
    if str(git_commit) != git_commit.lower() or len(git_commit) != 40 or any(
        char not in "0123456789abcdef" for char in git_commit
    ):
        raise ValueError("git_commit must be an exact lowercase 40-character SHA")
    if not run_id:
        raise ValueError("run_id is required and must be stable for resume")
    if checkpoint_dir is None:
        checkpoint_dir = output_jsonl.parent / "checkpoint"
    checkpoint_dir = Path(checkpoint_dir)
    config = _checkpoint_config(
        families=families,
        regimes=regimes,
        analyses=analyses,
        tasks=tasks,
        models=models,
        conditions=conditions,
        outer_number=outer_number,
        require_full=require_full,
        workers=workers,
        static_manifest_sha=static_manifest_sha,
    )
    lock_path = output_jsonl.parent / "run.lock"
    lock_metadata = {
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "run_id": run_id,
        "git_commit": git_commit,
        "cache_sha": cache_sha,
        "split_sha": split_sha,
        "static_cache_manifest_sha": static_manifest_sha,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    lock_context = ExclusiveRunLock(lock_path, lock_metadata) if checkpoint_dir else None
    if lock_context is None:
        raise AssertionError("checkpoint directory must be present for this runner")
    with lock_context:
        rows, checkpoint_manifest = _load_checkpoint(
            checkpoint_dir,
            cache_sha=cache_sha,
            split_sha=split_sha,
            static_manifest_sha=static_manifest_sha,
            git_commit=git_commit,
            run_id=run_id,
            config=config,
            resume=resume,
        )
        completed_keys = set(rows)
        bundles = []
        for family in families:
            for regime in regimes:
                for analysis in analyses:
                    split_rows = split_manifest[analysis]
                    if outer_number is not None:
                        if outer_number < 1 or outer_number > len(split_rows):
                            raise ValueError("outer_number outside available split range")
                        split_rows = [split_rows[outer_number - 1]]
                    for task in tasks:
                        for split_row in split_rows:
                            possible = {
                                (
                                    family,
                                    regime,
                                    analysis,
                                    task,
                                    model_name,
                                    condition,
                                    str(split_row["outer_fold"]),
                                    int(split_row["subject"]),
                                )
                                for model_name in models
                                for condition in conditions
                            }
                            if possible <= completed_keys:
                                continue
                            bundles.append({
                                "split_row": split_row,
                                "split_sha": split_sha,
                                "cache_sha": cache_sha,
                                "static_manifest_sha": static_manifest_sha,
                                "family": family,
                                "regime": regime,
                                "analysis": analysis,
                                "task": task,
                                "models": tuple(models),
                                "conditions": tuple(conditions),
                                "git_commit": git_commit,
                                "run_id": run_id,
                                "checkpoint_dir": str(checkpoint_dir),
                                "completed_keys": possible & completed_keys,
                            })

        def save_row(row):
            key = _row_key(row)
            if key in rows:
                if rows[key] != row:
                    raise AssertionError(f"duplicate key with different result: {key}")
                return
            _checkpoint_row(checkpoint_dir, row, rows, checkpoint_manifest)

        if workers == 1:
            _initialize_local(
                cache_path,
                static_cache_path,
                static_cache_manifest_path,
                cache_manifest_path,
            )
            for kwargs in bundles:
                for row in _run_outer_bundle(cache=_WORKER_CACHE, **kwargs):
                    save_row(row)
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(
                    str(cache_path.resolve()),
                    str(static_cache_path.resolve()),
                    str(static_cache_manifest_path.resolve()),
                    str(Path(cache_manifest_path).resolve()),
                ),
            ) as executor:
                pending = {
                    executor.submit(_run_bundle_process, kwargs): kwargs
                    for kwargs in bundles
                }
                for future in as_completed(pending):
                    for row in future.result():
                        save_row(row)

        ordered_rows = [rows[key] for key in sorted(rows, key=str)]
        atomic_write_jsonl(output_jsonl, ordered_rows)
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
        checkpoint_manifest["completed_row_count"] = len(ordered_rows)
        checkpoint_manifest["status"] = "COMPLETE"
        checkpoint_manifest["output_jsonl"] = str(output_jsonl)
        checkpoint_manifest["validation_json"] = str(validation_json)
        checkpoint_manifest["results_file_sha256"] = report["results_file_sha256"]
        checkpoint_manifest["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_write_json(checkpoint_dir / "manifest.json", checkpoint_manifest)
        return ordered_rows, report


def _csv_tuple(value: str, allowed):
    values = tuple(item.strip() for item in value.split(",") if item.strip())
    unknown = set(values) - set(allowed)
    if unknown:
        raise argparse.ArgumentTypeError(f"unsupported values: {sorted(unknown)}")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the leakage-controlled seven-family A/C benchmark.")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--cache-manifest", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--static-cache", required=True, type=Path)
    parser.add_argument("--static-cache-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--regimes", default=",".join(REGIMES))
    parser.add_argument("--analyses", default=",".join(ANALYSES))
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--outer-number", type=int)
    parser.add_argument("--require-full", action="store_true")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--allow-infeasible-exact-sbs", action="store_true")
    args = parser.parse_args()
    families = _csv_tuple(args.families, FAMILIES)
    regimes = _csv_tuple(args.regimes, REGIMES)
    analyses = _csv_tuple(args.analyses, ANALYSES)
    tasks = _csv_tuple(args.tasks, TASKS)
    models = _csv_tuple(args.models, MODELS)
    conditions = _csv_tuple(args.conditions, CONDITIONS)
    rows, report = run_benchmark(
        args.cache,
        args.cache_manifest,
        args.splits,
        args.static_cache,
        args.static_cache_manifest,
        args.output,
        args.validation,
        git_commit=args.git_commit.lower(),
        run_id=args.run_id,
        families=families,
        regimes=regimes,
        analyses=analyses,
        tasks=tasks,
        models=models,
        conditions=conditions,
        outer_number=args.outer_number,
        require_full=args.require_full,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
        workers=args.workers,
        preflight_report=args.preflight_report,
        allow_infeasible_exact_sbs=args.allow_infeasible_exact_sbs,
    )
    print(json.dumps({
        "status": report["status"],
        "row_count": len(rows),
        "results_file_sha256": report["results_file_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
