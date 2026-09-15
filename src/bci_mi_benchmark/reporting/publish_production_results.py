"""Publish a completed integrated-7 production run in reviewable formats.

The production JSONL is kept as a gzip-compressed raw archive so that
predictions, selected subsets, and the complete SBS objects remain available
without exceeding GitHub's per-file limit. Smaller CSV exports expose the
performance matrix, outer-fold predictions, final retained subsets, and the
numeric SBS trajectories for routine inspection.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import shutil
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_SOURCE = Path(
    r"C:\Users\james\Documents\bci-mi-feature-benchmark\results"
    r"\seven_family_ac_v2_roi13_backbone19_legacy4\production"
)
DEFAULT_OUTPUT = Path(
    r"C:\Users\james\Documents\bci-mi-feature-benchmark\results"
    r"\seven_family_ac_v2_roi13_backbone19_legacy4\published"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def flatten_row(index: int, row: dict[str, Any]) -> dict[str, Any]:
    confusion = row.get("confusion_matrix") or [[None, None], [None, None]]
    sbs = row.get("sbs") or {}
    history = sbs.get("history") or []
    return {
        "row_index": index,
        "run_id": row.get("run_id"),
        "benchmark_id": row.get("benchmark_id"),
        "feature_family": row.get("feature_family"),
        "regime": row.get("regime"),
        "analysis": row.get("analysis"),
        "task": row.get("task"),
        "model": row.get("model"),
        "condition": row.get("condition"),
        "subject": row.get("subject"),
        "outer_fold": row.get("outer_fold"),
        "split_id": row.get("split_id"),
        "n_train": row.get("n_train"),
        "n_test": row.get("n_test"),
        "accuracy": row.get("accuracy"),
        "macro_f1": row.get("macro_f1"),
        "confusion_label_0": (row.get("confusion_labels") or [None, None])[0],
        "confusion_label_1": (row.get("confusion_labels") or [None, None])[1],
        "true_0_pred_0": confusion[0][0],
        "true_0_pred_1": confusion[0][1],
        "true_1_pred_0": confusion[1][0],
        "true_1_pred_1": confusion[1][1],
        "representation_feature_count": row.get("representation_feature_count"),
        "selected_feature_count": row.get("selected_feature_count"),
        "selected_feature_indices": "|".join(
            str(value) for value in row.get("selected_feature_indices") or []
        ),
        "model_params": json_text(row.get("model_params") or {}),
        "representation_params": json_text(row.get("representation_params") or {}),
        "selection_score": row.get("selection_score"),
        "selection_score_source": row.get("selection_score_source"),
        "sbs_best_step": sbs.get("best_step"),
        "sbs_best_score": sbs.get("best_score"),
        "sbs_best_subset_size": sbs.get("best_subset_size"),
        "sbs_history_steps": len(history),
        "relaxed_selection_saturated": row.get("relaxed_selection_saturated"),
        "y_true": "|".join(str(value) for value in row.get("y_true") or []),
        "y_pred": "|".join(str(value) for value in row.get("y_pred") or []),
    }


FLAT_FIELDS = [
    "row_index",
    "run_id",
    "benchmark_id",
    "feature_family",
    "regime",
    "analysis",
    "task",
    "model",
    "condition",
    "subject",
    "outer_fold",
    "split_id",
    "n_train",
    "n_test",
    "accuracy",
    "macro_f1",
    "confusion_label_0",
    "confusion_label_1",
    "true_0_pred_0",
    "true_0_pred_1",
    "true_1_pred_0",
    "true_1_pred_1",
    "representation_feature_count",
    "selected_feature_count",
    "selected_feature_indices",
    "model_params",
    "representation_params",
    "selection_score",
    "selection_score_source",
    "sbs_best_step",
    "sbs_best_score",
    "sbs_best_subset_size",
    "sbs_history_steps",
    "relaxed_selection_saturated",
    "y_true",
    "y_pred",
]


def write_flat_tables(source: Path, output: Path) -> tuple[int, int]:
    flat_path = output / "all_results_flat.csv"
    subsets_path = output / "retained_subsets.csv"
    history_path = output / "sbs_history.csv"
    performance_path = output / "performance_summary.csv"

    performance: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = (
        defaultdict(list)
    )
    row_count = 0
    history_count = 0
    with (
        source.open("r", encoding="utf-8") as source_handle,
        flat_path.open("w", newline="", encoding="utf-8") as flat_handle,
        subsets_path.open("w", newline="", encoding="utf-8") as subset_handle,
        history_path.open("w", newline="", encoding="utf-8") as history_handle,
    ):
        flat_writer = csv.DictWriter(flat_handle, fieldnames=FLAT_FIELDS)
        flat_writer.writeheader()
        subset_fields = [
            "row_index",
            "regime",
            "analysis",
            "task",
            "model",
            "condition",
            "subject",
            "outer_fold",
            "selected_feature_count",
            "selected_feature_indices",
            "sbs_best_step",
            "sbs_best_score",
            "sbs_best_subset_size",
        ]
        subset_writer = csv.DictWriter(subset_handle, fieldnames=subset_fields)
        subset_writer.writeheader()
        history_fields = [
            "row_index",
            "regime",
            "analysis",
            "task",
            "model",
            "condition",
            "subject",
            "outer_fold",
            "step",
            "removed_feature",
            "score",
            "subset_size",
            "candidate_tie_count",
        ]
        history_writer = csv.DictWriter(history_handle, fieldnames=history_fields)
        history_writer.writeheader()

        for row_index, line in enumerate(source_handle, start=1):
            row = json.loads(line)
            flat = flatten_row(row_index, row)
            flat_writer.writerow(flat)
            key = (
                row["regime"],
                row["analysis"],
                row["task"],
                row["model"],
                row["condition"],
            )
            performance[key].append(row)
            row_count += 1
            sbs = row.get("sbs")
            if not isinstance(sbs, dict):
                continue
            subset_writer.writerow(
                {
                    "row_index": row_index,
                    "regime": row["regime"],
                    "analysis": row["analysis"],
                    "task": row["task"],
                    "model": row["model"],
                    "condition": row["condition"],
                    "subject": row["subject"],
                    "outer_fold": row["outer_fold"],
                    "selected_feature_count": row.get("selected_feature_count"),
                    "selected_feature_indices": "|".join(
                        str(value)
                        for value in row.get("selected_feature_indices") or []
                    ),
                    "sbs_best_step": sbs.get("best_step"),
                    "sbs_best_score": sbs.get("best_score"),
                    "sbs_best_subset_size": sbs.get("best_subset_size"),
                }
            )
            for step, history_row in enumerate(sbs.get("history") or []):
                history_writer.writerow(
                    {
                        "row_index": row_index,
                        "regime": row["regime"],
                        "analysis": row["analysis"],
                        "task": row["task"],
                        "model": row["model"],
                        "condition": row["condition"],
                        "subject": row["subject"],
                        "outer_fold": row["outer_fold"],
                        "step": step,
                        "removed_feature": history_row.get("removed_feature"),
                        "score": history_row.get("score"),
                        "subset_size": history_row.get("subset_size"),
                        "candidate_tie_count": history_row.get(
                            "candidate_tie_count"
                        ),
                    }
                )
                history_count += 1

    performance_fields = [
        "regime",
        "analysis",
        "task",
        "model",
        "condition",
        "row_count",
        "n_test_total",
        "accuracy_mean",
        "accuracy_sd",
        "macro_f1_mean",
        "macro_f1_sd",
        "selected_feature_count_min",
        "selected_feature_count_max",
        "selected_feature_count_mean",
    ]
    with performance_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=performance_fields)
        writer.writeheader()
        for key in sorted(performance):
            regime, analysis, task, model, condition = key
            rows = performance[key]
            accuracy = [float(row["accuracy"]) for row in rows]
            macro_f1 = [float(row["macro_f1"]) for row in rows]
            counts = [int(row["selected_feature_count"]) for row in rows]
            writer.writerow(
                {
                    "regime": regime,
                    "analysis": analysis,
                    "task": task,
                    "model": model,
                    "condition": condition,
                    "row_count": len(rows),
                    "n_test_total": sum(int(row["n_test"]) for row in rows),
                    "accuracy_mean": f"{statistics.mean(accuracy):.12f}",
                    "accuracy_sd": f"{statistics.pstdev(accuracy):.12f}",
                    "macro_f1_mean": f"{statistics.mean(macro_f1):.12f}",
                    "macro_f1_sd": f"{statistics.pstdev(macro_f1):.12f}",
                    "selected_feature_count_min": min(counts),
                    "selected_feature_count_max": max(counts),
                    "selected_feature_count_mean": f"{statistics.mean(counts):.6f}",
                }
            )
    return row_count, history_count


def copy_raw_archive(source_file: Path, output_file: Path) -> None:
    with source_file.open("rb") as source_handle, gzip.open(
        output_file, "wb", compresslevel=9
    ) as output_handle:
        shutil.copyfileobj(source_handle, output_handle, length=1024 * 1024)


def write_manifest(
    *,
    source: Path,
    output: Path,
    row_count: int,
    history_count: int,
    validation: dict[str, Any],
    checkpoint_manifest: dict[str, Any],
) -> dict[str, Any]:
    files = {}
    for path in sorted(output.iterdir()):
        if path.name == "published_manifest.json":
            continue
        if path.is_file():
            files[path.name] = {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
    return {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_directory": str(source.resolve()),
        "source_results_file": str((source / "all_results.jsonl").resolve()),
        "source_results_sha256": sha256(source / "all_results.jsonl"),
        "published_row_count": row_count,
        "expected_row_count": validation.get("row_count"),
        "sbs_history_row_count": history_count,
        "validation": validation,
        "checkpoint_contract": {
            "status": checkpoint_manifest.get("status"),
            "completed_row_count": checkpoint_manifest.get("completed_row_count"),
            "expected_row_count": checkpoint_manifest.get("expected_row_count"),
            "last_progress_utc": checkpoint_manifest.get("last_progress_utc"),
            "git_commit": checkpoint_manifest.get("git_commit"),
            "run_id": checkpoint_manifest.get("run_id"),
            "config": checkpoint_manifest.get("config"),
        },
        "files": files,
        "notes": [
            "all_results.jsonl.gz is the complete raw 1,440-row JSONL export.",
            "all_results_flat.csv exposes metrics, confusion counts, predictions, and selected feature indices.",
            "sbs_history.csv exposes every numeric SBS trajectory step; the raw archive retains each step's selected index list.",
            "The live production runner was complete before this package was generated.",
        ],
    }


def write_readme(path: Path, manifest: dict[str, Any]) -> None:
    path.write_text(
        "\n".join(
            [
                "# Integrated-7 production results",
                "",
                "This directory publishes the completed integrated-7 run "
                "with 1,440 validated rows. The raw JSONL is compressed "
                "only for transport; decompressing it reproduces the full "
                "per-row result objects, including y_true, y_pred, selected "
                "features, fit-scope records, and complete SBS objects.",
                "",
                "The run contract is integrated_7 only: all seven component "
                "families are combined in one feature vector, with A/C, "
                "KNN/LDA/SVM, strict_nested/relaxed, inter_subject/"
                "within_subject, and all four tasks.",
                "",
                "Files:",
                "",
                "- all_results.jsonl.gz: complete raw result archive.",
                "- all_results_flat.csv: one flattened row per outer result "
                "with metrics, confusion counts, predictions, and selected "
                "feature indices.",
                "- performance_summary.csv: 96 configuration-level summary "
                "rows.",
                "- retained_subsets.csv: final retained subset per C row.",
                "- sbs_history.csv: every numeric SBS trajectory step.",
                "- validation.json: PASS validation sidecar copied from the "
                "completed run.",
                "- checkpoint_manifest.json: completion and protocol "
                "contract record.",
                "- published_manifest.json: hashes and provenance for this "
                "published package.",
                "",
                "The separate confusion-matrix figures are published in "
                "figures/confusion_matrices and are not the source of this "
                "run package.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def publish(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    source = source.resolve()
    output = output.resolve()
    results_file = source / "all_results.jsonl"
    validation_file = source / "validation.json"
    checkpoint_file = source / "checkpoint" / "manifest.json"
    if not results_file.is_file():
        raise FileNotFoundError(results_file)
    if not validation_file.is_file() or not checkpoint_file.is_file():
        raise FileNotFoundError("Completed validation/checkpoint metadata is missing")

    validation = json.loads(validation_file.read_text(encoding="utf-8"))
    checkpoint_manifest = json.loads(
        checkpoint_file.read_text(encoding="utf-8")
    )
    if validation.get("status") != "PASS" or validation.get("row_count") != 1440:
        raise ValueError("The production validation sidecar is not a complete PASS")
    if checkpoint_manifest.get("status") != "COMPLETE":
        raise ValueError(
            "The checkpoint manifest is not COMPLETE: "
            f"{checkpoint_manifest.get('status')!r}"
        )

    output.mkdir(parents=True, exist_ok=True)
    copy_raw_archive(results_file, output / "all_results.jsonl.gz")
    row_count, history_count = write_flat_tables(source / "all_results.jsonl", output)
    shutil.copyfile(validation_file, output / "validation.json")
    shutil.copyfile(checkpoint_file, output / "checkpoint_manifest.json")
    shutil.copyfile(source / "run.stdout.log", output / "run.stdout.log")
    shutil.copyfile(source / "run.stderr.log", output / "run.stderr.log")
    manifest = write_manifest(
        source=source,
        output=output,
        row_count=row_count,
        history_count=history_count,
        validation=validation,
        checkpoint_manifest=checkpoint_manifest,
    )
    write_readme(output / "README.md", manifest)
    manifest["files"]["README.md"] = {
        "bytes": (output / "README.md").stat().st_size,
        "sha256": sha256(output / "README.md"),
    }
    (output / "published_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Publish a completed integrated-7 production run."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    manifest = publish(args.source, args.output)
    raw = manifest["files"]["all_results.jsonl.gz"]
    print(
        f"Published {manifest['published_row_count']} rows and "
        f"{manifest['sbs_history_row_count']} SBS history rows."
    )
    print(f"Raw gzip bytes: {raw['bytes']}")
    print(f"Output: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
