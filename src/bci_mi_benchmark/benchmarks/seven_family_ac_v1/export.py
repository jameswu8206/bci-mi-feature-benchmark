"""Flat web-readable exports for a completed seven-family run."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import FAMILIES
from .static_cache import _read_npz, restricted_coherence_columns
from .validation import read_jsonl


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _feature_names_for_row(row: dict, static_arrays: dict | None):
    family = row["feature_family"]
    if family == "sensorimotor_bp":
        channels = ("C3", "C4", "FC3", "FC4", "CP3", "CP4")
        bands = ("mu", "beta_low", "beta_high")
        return [f"logBP_{ch}_{band}" for ch in channels for band in bands] + [
            f"LAT_C4_minus_C3_{band}" for band in bands
        ]
    if family == "csp":
        n = int(row["representation_params"]["n_components"])
        return [f"CSP_8_30_c{i + 1}" for i in range(n)]
    if family == "fbcsp":
        n = int(row["representation_params"]["n_components"])
        return [
            f"CSP_{low:g}_{high:g}_c{i + 1}"
            for low, high in ((8, 13), (13, 20), (20, 30))
            for i in range(n)
        ]
    if family == "integrated_7":
        if static_arrays is None:
            return []
        csp_n = int(row["representation_params"]["csp_n_components"])
        fbcsp_n = int(row["representation_params"]["fbcsp_n_components"])
        names = [
            f"sensorimotor_bp::{name}"
            for name in (
                [
                    f"logBP_{ch}_{band}"
                    for ch in ("C3", "C4", "FC3", "FC4", "CP3", "CP4")
                    for band in ("mu", "beta_low", "beta_high")
                ]
                + [
                    f"LAT_C4_minus_C3_{band}"
                    for band in ("mu", "beta_low", "beta_high")
                ]
            )
        ]
        names.extend(
            f"csp::CSP_8_30_c{i + 1}" for i in range(csp_n)
        )
        names.extend(
            f"fbcsp::CSP_{low:g}_{high:g}_c{i + 1}"
            for low, high in ((8, 13), (13, 20), (20, 30))
            for i in range(fbcsp_n)
        )
        static_ranges = {
            "legacy_bp": (0, 174),
            "hfd": (174 + 2436, 174 + 2436 + 29),
            "kfd": (174 + 2436 + 29, 2668),
        }
        for static_family in ("legacy_bp", "coherence", "hfd", "kfd"):
            if static_family == "coherence":
                _indices, static_names = restricted_coherence_columns(
                    static_arrays["feature_names"]
                )
            else:
                start, end = static_ranges[static_family]
                static_names = static_arrays["feature_names"].astype(str).tolist()[start:end]
            names.extend(f"{static_family}::{name}" for name in static_names)
        return names
    if static_arrays is None:
        return []
    if family == "coherence":
        _indices, names = restricted_coherence_columns(static_arrays["feature_names"])
        return names
    ranges = {
        "legacy_bp": (0, 174),
        "hfd": (174 + 2436, 174 + 2436 + 29),
        "kfd": (174 + 2436 + 29, 2668),
    }
    start, end = ranges[family]
    return static_arrays["feature_names"].astype(str).tolist()[start:end]


def export_results(
    results_jsonl: str | Path,
    output_dir: str | Path,
    *,
    static_cache_path: str | Path | None = None,
) -> dict:
    rows = read_jsonl(results_jsonl)
    output_dir = Path(output_dir)
    static_arrays = _read_npz(static_cache_path) if static_cache_path else None
    accuracy_rows = []
    subset_rows = []
    history_rows = []
    feature_rows = []
    grouped = defaultdict(list)
    for row in rows:
        key = (
            row["feature_family"], row["regime"], row["analysis"], row["task"],
            row["model"], row["condition"],
        )
        grouped[key].append(row)
        names = _feature_names_for_row(row, static_arrays)
        selected_indices = list(map(int, row["selected_feature_indices"]))
        selected_names = [
            names[index] if index < len(names) else ""
            for index in selected_indices
        ]
        accuracy_rows.append({
            "feature_family": row["feature_family"],
            "regime": row["regime"],
            "analysis": row["analysis"],
            "task": row["task"],
            "model": row["model"],
            "condition": row["condition"],
            "subject": row["subject"],
            "outer_fold": row["outer_fold"],
            "accuracy": row["accuracy"],
            "macro_f1": row["macro_f1"],
            "n_test": row["n_test"],
            "representation_feature_count": row["representation_feature_count"],
            "selected_feature_count": row["selected_feature_count"],
            "selection_score": row["selection_score"],
            "selected_feature_indices": _json(selected_indices),
            "selected_feature_names": _json(selected_names),
        })
        subset_rows.append({
            "feature_family": row["feature_family"],
            "regime": row["regime"],
            "analysis": row["analysis"],
            "task": row["task"],
            "model": row["model"],
            "condition": row["condition"],
            "subject": row["subject"],
            "outer_fold": row["outer_fold"],
            "representation_params": _json(row["representation_params"]),
            "model_params": _json(row["model_params"]),
            "feature_name_order_sha256": row["feature_name_order_sha256"],
            "selected_feature_count": row["selected_feature_count"],
            "selected_feature_indices": _json(row["selected_feature_indices"]),
            "selected_feature_names": _json(selected_names),
            "sbs_available": row["sbs"] is not None,
            "sbs_best_score": row["sbs"]["best_score"] if row["sbs"] else "",
            "sbs_best_step": row["sbs"]["best_step"] if row["sbs"] else "",
            "handoff_id": row["a_to_c_handoff"]["handoff_id"],
        })
        for rank, index in enumerate(selected_indices, start=1):
            feature_rows.append({
                "feature_family": row["feature_family"],
                "regime": row["regime"],
                "analysis": row["analysis"],
                "task": row["task"],
                "model": row["model"],
                "condition": row["condition"],
                "subject": row["subject"],
                "outer_fold": row["outer_fold"],
                "rank": rank,
                "feature_index": index,
                "feature_name": names[index] if index < len(names) else "",
            })
        if row["sbs"] is not None:
            for step_index, step in enumerate(row["sbs"]["history"]):
                history_rows.append({
                    "feature_family": row["feature_family"],
                    "regime": row["regime"],
                    "analysis": row["analysis"],
                    "task": row["task"],
                    "model": row["model"],
                    "condition": row["condition"],
                    "subject": row["subject"],
                    "outer_fold": row["outer_fold"],
                    "step_index": step_index,
                    "subset_size": step["subset_size"],
                    "removed_feature": step["removed_feature"],
                    "removed_feature_name": (
                        names[int(step["removed_feature"])]
                        if step["removed_feature"] is not None
                        and int(step["removed_feature"]) < len(names)
                        else ""
                    ),
                    "score": step["score"],
                    "candidate_tie_count": step.get("candidate_tie_count", ""),
                    "selected_indices": _json(step["selected_indices"]),
                    "best_step": row["sbs"]["best_step"],
                })

    summary_rows = []
    for key, group in sorted(grouped.items(), key=str):
        accuracies = np.asarray([float(row["accuracy"]) for row in group])
        macro_f1 = np.asarray([float(row["macro_f1"]) for row in group])
        summary_rows.append({
            "feature_family": key[0],
            "regime": key[1],
            "analysis": key[2],
            "task": key[3],
            "model": key[4],
            "condition": key[5],
            "n_splits": len(group),
            "accuracy_mean": float(np.mean(accuracies)),
            "accuracy_sd": float(np.std(accuracies, ddof=1)) if len(group) > 1 else 0.0,
            "accuracy_min": float(np.min(accuracies)),
            "accuracy_max": float(np.max(accuracies)),
            "macro_f1_mean": float(np.mean(macro_f1)),
            "macro_f1_sd": float(np.std(macro_f1, ddof=1)) if len(group) > 1 else 0.0,
        })

    _write_csv(output_dir / "accuracy_by_split.csv", accuracy_rows, list(accuracy_rows[0]))
    _write_csv(output_dir / "accuracy_summary.csv", summary_rows, list(summary_rows[0]))
    _write_csv(output_dir / "retained_subsets.csv", subset_rows, list(subset_rows[0]))
    _write_csv(output_dir / "retained_subset_features.csv", feature_rows, list(feature_rows[0]))
    if history_rows:
        _write_csv(output_dir / "sbs_history_by_step.csv", history_rows, list(history_rows[0]))
    return {
        "status": "PASS",
        "source_rows": len(rows),
        "accuracy_rows": len(accuracy_rows),
        "summary_rows": len(summary_rows),
        "subset_rows": len(subset_rows),
        "feature_rows": len(feature_rows),
        "history_rows": len(history_rows),
        "output_dir": str(output_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export completed seven-family benchmark results.")
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--static-cache", type=Path)
    args = parser.parse_args()
    print(json.dumps(export_results(args.results, args.output_dir, static_cache_path=args.static_cache), indent=2))


if __name__ == "__main__":
    main()
