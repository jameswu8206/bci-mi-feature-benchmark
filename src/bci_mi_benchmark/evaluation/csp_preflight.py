"""Representation-only numerical preflight for the real epoch cache.

This deliberately exercises only the strict nested CSP/FBCSP fit scopes.  It
does not select models, run SBS, or inspect outer-test samples while fitting a
learned representation.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import traceback

import numpy as np

from bci_mi_benchmark.data.epoch_cache import (
    load_epoch_cache,
    validate_completed_cache_manifest,
)
from bci_mi_benchmark.data.provenance import sha256_file, software_versions, write_json
from bci_mi_benchmark.evaluation.splits import make_inner_inter, make_inner_within
from bci_mi_benchmark.evaluation.tasks import filter_indices_for_task
from bci_mi_benchmark.features.representations import fit_representation


PREFLIGHT_FAMILIES = ("csp", "fbcsp")
PREFLIGHT_TASKS = ("left_right", "rest_left", "rest_right", "three_class")
PREFLIGHT_COMPONENTS = 8

_PREFLIGHT_WORKER_CACHE = None


def _init_preflight_worker(cache_path: str) -> None:
    global _PREFLIGHT_WORKER_CACHE
    import mne
    mne.set_log_level("ERROR")
    _PREFLIGHT_WORKER_CACHE = load_epoch_cache(cache_path)


def _preflight_process_job(job: tuple[dict, str]) -> dict:
    scope, family = job
    cache = _PREFLIGHT_WORKER_CACHE
    if cache is None:
        raise RuntimeError("preflight worker cache was not initialized")
    return _preflight_one(
        scope,
        family,
        cache["X_epochs"],
        cache["y"].astype(int),
        float(cache["sfreq"][0]),
        tuple(map(str, cache["channel_names"].tolist())),
    )


def _load_split_manifest(path: str | Path, cache_sha: str) -> tuple[dict, str]:
    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    split_sha = sha256_file(path)
    if manifest.get("cache_file_sha256") != cache_sha:
        raise ValueError("split manifest is not bound to the supplied cache SHA")
    if manifest.get("outer_seed") != 42:
        raise ValueError("split manifest outer seed must be 42")
    return manifest, split_sha


def _scope_records(cache: dict, split_manifest: dict):
    """Yield every strict inner-train and outer-refit global-index scope."""
    y_all = cache["y"].astype(int)
    subjects_all = cache["subjects"].astype(int)
    for analysis, split_rows in (("inter_subject", split_manifest["inter_subject"]),
                                 ("within_subject", split_manifest["within_subject"])):
        for split_row in split_rows:
            for task in PREFLIGHT_TASKS:
                outer_train = filter_indices_for_task(
                    np.asarray(split_row["train_indices"], dtype=int), y_all, task
                )
                outer_test = filter_indices_for_task(
                    np.asarray(split_row["test_indices"], dtype=int), y_all, task
                )
                if analysis == "inter_subject":
                    inner_splits = make_inner_inter(subjects_all[outer_train])
                else:
                    inner_splits = make_inner_within(
                        y_all[outer_train], int(split_row["subject"]), int(split_row["outer_fold"])
                    )
                for inner_tr, inner_va, meta in inner_splits:
                    yield {
                        "phase": "inner_selection",
                        "analysis": analysis,
                        "task": task,
                        "subject": int(split_row["subject"]),
                        "outer_fold": split_row["outer_fold"],
                        "inner_fold": int(meta["inner_fold"]),
                        "held_out_subject": meta.get("held_out_subject"),
                        "fit_indices": outer_train[np.asarray(inner_tr, dtype=int)],
                        "transform_indices": outer_train[np.asarray(inner_va, dtype=int)],
                        "outer_train_indices": outer_train,
                        "outer_test_indices": outer_test,
                    }
                yield {
                    "phase": "outer_refit",
                    "analysis": analysis,
                    "task": task,
                    "subject": int(split_row["subject"]),
                    "outer_fold": split_row["outer_fold"],
                    "inner_fold": None,
                    "held_out_subject": None,
                    "fit_indices": outer_train,
                    "transform_indices": outer_train,
                    "outer_train_indices": outer_train,
                    "outer_test_indices": outer_test,
                }


def _covariance_diagnostics(X: np.ndarray) -> dict:
    """Return bounded diagnostics useful when a real-data fit fails."""
    channels = np.asarray(X, dtype=float).transpose(1, 0, 2).reshape(X.shape[1], -1)
    cov = np.cov(channels, rowvar=True)
    cov = (cov + cov.T) / 2.0
    eigenvalues = np.linalg.eigvalsh(cov)
    return {
        "raw_channel_matrix_rank": int(np.linalg.matrix_rank(channels)),
        "raw_covariance_rank": int(np.linalg.matrix_rank(cov)),
        "raw_covariance_eigenvalue_min": float(eigenvalues.min()),
        "raw_covariance_eigenvalue_max": float(eigenvalues.max()),
    }


def _preflight_one(
    scope: dict,
    family: str,
    X: np.ndarray,
    y: np.ndarray,
    sfreq: float,
    channel_names: tuple[str, ...],
) -> dict:
    fit_indices = np.asarray(scope["fit_indices"], dtype=int)
    transform_indices = np.asarray(scope["transform_indices"], dtype=int)
    rep_params = {"n_components": PREFLIGHT_COMPONENTS}
    result = {
        "family": family,
        "representation_params": dict(rep_params),
        "n_components": PREFLIGHT_COMPONENTS,
        "phase": scope["phase"],
        "analysis": scope["analysis"],
        "task": scope["task"],
        "subject": scope["subject"],
        "outer_fold": scope["outer_fold"],
        "inner_fold": scope["inner_fold"],
        "held_out_subject": scope["held_out_subject"],
        "fit_count": int(len(fit_indices)),
        "transform_count": int(len(transform_indices)),
    }
    # Keep the scope identities without storing every large index list.
    result["fit_indices_sha256"] = hashlib.sha256(
        np.ascontiguousarray(fit_indices, dtype=np.int64).tobytes()
    ).hexdigest()
    result["transform_indices_sha256"] = hashlib.sha256(
        np.ascontiguousarray(transform_indices, dtype=np.int64).tobytes()
    ).hexdigest()
    try:
        fitted, train_features, names = fit_representation(
            family,
            rep_params,
            X[fit_indices],
            y[fit_indices],
            sfreq,
            channel_names,
        )
        eval_features, eval_names = fitted.transform(X[transform_indices])
        if list(names) != list(eval_names):
            raise AssertionError("preflight representation feature-name mismatch")
        if not np.isfinite(train_features).all() or not np.isfinite(eval_features).all():
            raise AssertionError("preflight representation produced non-finite features")
        result.update({
            "status": "PASS",
            "feature_count": int(train_features.shape[1]),
            "train_shape": list(train_features.shape),
            "transform_shape": list(eval_features.shape),
        })
    except Exception as exc:
        result.update({
            "status": "FAIL",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "covariance_diagnostics": _covariance_diagnostics(X[fit_indices]),
        })
    return result


def run_preflight(
    cache_path: str | Path,
    cache_manifest_path: str | Path,
    split_manifest_path: str | Path,
    output_json: str | Path,
    *,
    git_commit: str,
    families=PREFLIGHT_FAMILIES,
    workers: int = 1,
) -> dict:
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

    X = cache["X_epochs"]
    y = cache["y"].astype(int)
    sfreq = float(cache["sfreq"][0])
    channel_names = tuple(map(str, cache["channel_names"].tolist()))
    records = []

    for family in families:
        if family not in PREFLIGHT_FAMILIES:
            raise ValueError(f"unsupported preflight family: {family}")

    jobs = []
    for scope in _scope_records(cache, split_manifest):
        for family in families:
            jobs.append((len(jobs), scope, family))

    checked = 0
    cache_for_workers = str(cache_path.resolve())
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_preflight_worker,
        initargs=(cache_for_workers,),
    ) as executor:
        pending = {
            executor.submit(_preflight_process_job, (scope, family)): order
            for order, scope, family in jobs
        }
        for future in as_completed(pending):
            order = pending[future]
            result = future.result()
            checked += 1
            if result["status"] == "FAIL":
                report = {
                    "status": "FAIL",
                    "failure": result,
                    "checked_scopes_before_failure": checked,
                    "cache_file_sha256": cache_sha,
                    "split_manifest_sha256": split_sha,
                    "git_commit": git_commit,
                    "workers": workers,
                    "software_versions": software_versions(),
                }
                write_json(output_json, report)
                raise RuntimeError(json.dumps(report, indent=2))
            records.append((order, result))

    records = [result for _, result in sorted(records, key=lambda item: item[0])]

    report = {
        "status": "PASS",
        "checked_scopes": checked,
        "families": list(families),
        "n_components": PREFLIGHT_COMPONENTS,
        "workers": workers,
        "parallel_backend": "processes",
        "cache_file_sha256": cache_sha,
        "split_manifest_sha256": split_sha,
        "git_commit": git_commit,
        "software_versions": software_versions(),
        "records": records,
    }
    write_json(output_json, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run representation-only real-cache CSP/FBCSP numerical preflight.")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--cache-manifest", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--families", default=",".join(PREFLIGHT_FAMILIES))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    families = tuple(x.strip() for x in args.families.split(",") if x.strip())
    report = run_preflight(
        args.cache,
        args.cache_manifest,
        args.splits,
        args.output,
        git_commit=args.git_commit,
        families=families,
        workers=args.workers,
    )
    print(json.dumps({
        "status": report["status"],
        "checked_scopes": report["checked_scopes"],
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
