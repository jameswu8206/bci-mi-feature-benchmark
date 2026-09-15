"""Publication-oriented pooled confusion matrices for the completed L/R runs.

The command in this module is deliberately prediction-first: it never rebuilds
a confusion matrix from accuracy or macro-F1 summaries. It selects the
requested completed configurations, concatenates the five within-subject
outer-test prediction folds for each participant, validates the expected
80-trial pool, and then computes all displayed values from y_true and y_pred.

The historical V3 archive stores Condition C as condition == fisher_sbs.
That mapping is explicit because it is documented in the V3 result package; it
is not inferred from the observed scores.

Example (lab-PC defaults):

    python -m bci_mi_benchmark.reporting.confusion_matrices

Use --help to override the source archives or output directory.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import confusion_matrix, f1_score, recall_score


SUBJECTS = (1, 2, 3, 4, 5)
FOLD_COUNT = 5
TRIALS_PER_FOLD = 16
POOLED_TRIALS = FOLD_COUNT * TRIALS_PER_FOLD
LABELS = ("Left", "Right")
LABEL_IDS = (0, 1)

DEFAULT_V3_NESTED = Path(
    r"C:\Users\james\Documents\Codex\2026-09-08\can-u-locate-the-bci-lab"
    r"\bci-lab-project\implementation\results\final_5_subjects\traceability"
    r"\nested_fold_results.json.gz"
)
DEFAULT_V3_NON_NESTED = Path(
    r"C:\Users\james\Documents\Codex\2026-09-08\can-u-locate-the-bci-lab"
    r"\bci-lab-project\implementation\results\final_5_subjects\traceability"
    r"\non_nested_fold_results.json.gz"
)
DEFAULT_INTEGRATED_3 = Path(
    r"C:\Users\james\Documents\bci-mi-feature-benchmark\results"
    r"\integrated_3_bundled\all_conditions_opt.jsonl"
)
DEFAULT_OUTPUT_DIR = Path(
    r"C:\Users\james\Documents\bci-mi-feature-benchmark\figures"
    r"\confusion_matrices"
)


@dataclass(frozen=True)
class FigureSpec:
    figure_id: str
    title: str
    source_id: str
    source_type: str
    filters: Mapping[str, Any]


FIGURE_SPECS = (
    FigureSpec(
        figure_id="v3_strict_nested_c_knn",
        title="V3 strict nested — Condition C / KNN — Left-vs-Right",
        source_id="v3_nested",
        source_type="v3_nested",
        filters={
            "analysis": "within_subject",
            "task": "left_right",
            "model": "KNN",
            "condition": "fisher_sbs",
        },
    ),
    FigureSpec(
        figure_id="integrated_3_strict_nested_a_svm",
        title="integrated_3 strict nested — Condition A / SVM — Left-vs-Right",
        source_id="integrated_3",
        source_type="integrated_3",
        filters={
            "feature_family": "integrated_3",
            "regime": "strict_nested",
            "analysis": "within_subject",
            "task": "left_right",
            "model": "SVM",
            "condition": "A",
        },
    ),
    FigureSpec(
        figure_id="v3_old_non_nested_c_knn",
        title="V3 old non-nested — Condition C / KNN — Left-vs-Right",
        source_id="v3_non_nested",
        source_type="v3_non_nested",
        filters={
            "analysis": "within_subject",
            "task": "left_right",
            "model": "KNN",
            "condition": "fisher_sbs",
        },
    ),
    FigureSpec(
        figure_id="integrated_3_relaxed_a_svm",
        title=(
            "integrated_3 relaxed outer-CV diagnostic — "
            "Condition A / SVM — Left-vs-Right"
        ),
        source_id="integrated_3",
        source_type="integrated_3",
        filters={
            "feature_family": "integrated_3",
            "regime": "relaxed",
            "analysis": "within_subject",
            "task": "left_right",
            "model": "SVM",
            "condition": "A",
        },
    ),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_gzip_json(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            rows.append(row)
    return rows


def _load_sources(
    *,
    v3_nested_path: Path,
    v3_non_nested_path: Path,
    integrated_3_path: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    source_paths = {
        "v3_nested": v3_nested_path,
        "v3_non_nested": v3_non_nested_path,
        "integrated_3": integrated_3_path,
    }
    for source_id, path in source_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{source_id} source file does not exist: {path}")

    v3_nested = _load_gzip_json(v3_nested_path)
    if not isinstance(v3_nested, list):
        raise ValueError("The authoritative V3 nested archive must contain a list")

    non_nested_payload = _load_gzip_json(v3_non_nested_path)
    if not isinstance(non_nested_payload, dict) or not isinstance(
        non_nested_payload.get("fold_rows"), list
    ):
        raise ValueError(
            "The V3 old non-nested archive must contain a fold_rows list"
        )

    integrated_3 = _load_jsonl(integrated_3_path)

    rows = {
        "v3_nested": v3_nested,
        "v3_non_nested": non_nested_payload["fold_rows"],
        "integrated_3": integrated_3,
    }
    metadata = {
        source_id: {
            "path": str(path.resolve()),
            "sha256": _sha256(path),
            "row_count": len(rows[source_id]),
        }
        for source_id, path in source_paths.items()
    }
    return rows, metadata


def _load_integrated_validation(path: Path, results_path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Integrated-3 validation sidecar does not exist: {path}"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "PASS":
        raise ValueError(
            "Integrated-3 validation sidecar is not PASS: "
            f"{payload.get('status')!r}"
        )
    expected_hash = payload.get("results_file_sha256")
    actual_hash = _sha256(results_path)
    if expected_hash != actual_hash:
        raise ValueError(
            "Integrated-3 validation sidecar hash does not match the JSONL "
            f"source: expected {expected_hash}, got {actual_hash}"
        )
    if payload.get("row_count") != 1440:
        raise ValueError(
            "Integrated-3 validation sidecar does not describe the complete "
            f"1440-row export: {payload.get('row_count')!r}"
        )
    return {
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "status": payload.get("status"),
        "row_count": payload.get("row_count"),
        "results_file_sha256": expected_hash,
        "git_commit": payload.get("git_commit"),
        "run_id": payload.get("run_id"),
        "split_manifest_sha256": payload.get("split_manifest_sha256"),
    }


def _matches(row: Mapping[str, Any], filters: Mapping[str, Any]) -> bool:
    return all(row.get(key) == value for key, value in filters.items())


def _fold_sort_key(row: Mapping[str, Any]) -> tuple[int, str]:
    value = row.get("outer_fold")
    try:
        return (0, f"{int(value):08d}")
    except (TypeError, ValueError):
        return (1, str(value))


def _select_rows(
    rows: Iterable[dict[str, Any]], spec: FigureSpec
) -> list[dict[str, Any]]:
    selected = [row for row in rows if _matches(row, spec.filters)]
    if len(selected) != len(SUBJECTS) * FOLD_COUNT:
        raise ValueError(
            f"{spec.figure_id}: expected {len(SUBJECTS) * FOLD_COUNT} "
            f"matching fold rows, found {len(selected)}"
        )

    subjects = sorted({int(row["subject"]) for row in selected})
    if tuple(subjects) != SUBJECTS:
        raise ValueError(
            f"{spec.figure_id}: expected subjects {SUBJECTS}, found {subjects}"
        )

    for subject in SUBJECTS:
        subject_rows = [row for row in selected if int(row["subject"]) == subject]
        fold_values = [str(row.get("outer_fold")) for row in subject_rows]
        if len(subject_rows) != FOLD_COUNT or len(set(fold_values)) != FOLD_COUNT:
            raise ValueError(
                f"{spec.figure_id}: subject {subject} does not have exactly "
                f"{FOLD_COUNT} unique outer folds: {fold_values}"
            )
        for row in subject_rows:
            y_true = row.get("y_true")
            y_pred = row.get("y_pred")
            test_indices = row.get("test_indices")
            if not isinstance(y_true, list) or not isinstance(y_pred, list):
                raise ValueError(
                    f"{spec.figure_id}: a selected row has no list predictions"
                )
            if len(y_true) != TRIALS_PER_FOLD or len(y_pred) != TRIALS_PER_FOLD:
                raise ValueError(
                    f"{spec.figure_id}: subject {subject}, fold "
                    f"{row.get('outer_fold')} is not a {TRIALS_PER_FOLD}-trial "
                    "outer-test fold"
                )
            if not isinstance(test_indices, list) or len(test_indices) != len(
                y_true
            ):
                raise ValueError(
                    f"{spec.figure_id}: test_indices and y_true lengths differ"
                )
            if len(set(test_indices)) != len(test_indices):
                raise ValueError(
                    f"{spec.figure_id}: duplicate test indices within an outer fold"
                )
        all_indices = [
            index
            for row in subject_rows
            for index in row["test_indices"]
        ]
        if len(set(all_indices)) != POOLED_TRIALS:
            raise ValueError(
                f"{spec.figure_id}: subject {subject} outer-test folds are not "
                f"disjoint and complete ({len(set(all_indices))} unique indices)"
            )
    return selected


def _normalize_labels(
    row: Mapping[str, Any], source_type: str
) -> tuple[np.ndarray, np.ndarray]:
    if source_type.startswith("v3"):
        classes = tuple(row.get("classes", ()))
        if classes != ("Left MI", "Right MI"):
            raise ValueError(
                "V3 left-right row does not declare classes "
                f"('Left MI', 'Right MI'): {classes!r}"
            )
        mapping = {0: 0, 1: 1}
    else:
        if list(row.get("confusion_labels", ())) != [31, 32]:
            raise ValueError(
                "Integrated-3 left-right row does not declare trigger labels "
                "[31, 32]"
            )
        mapping = {31: 0, 32: 1}

    try:
        y_true = np.asarray([mapping[int(value)] for value in row["y_true"]])
        y_pred = np.asarray([mapping[int(value)] for value in row["y_pred"]])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Selected predictions contain an unexpected label") from exc
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError("Selected predictions are not matching one-dimensional arrays")
    return y_true, y_pred


def _aggregate_subjects(
    selected_rows: Iterable[dict[str, Any]], source_type: str
) -> list[dict[str, Any]]:
    by_subject: dict[int, list[dict[str, Any]]] = {subject: [] for subject in SUBJECTS}
    for row in selected_rows:
        by_subject[int(row["subject"])].append(row)

    summaries: list[dict[str, Any]] = []
    for subject in SUBJECTS:
        subject_rows = sorted(by_subject[subject], key=_fold_sort_key)
        true_parts: list[np.ndarray] = []
        pred_parts: list[np.ndarray] = []
        for row in subject_rows:
            y_true, y_pred = _normalize_labels(row, source_type)
            true_parts.append(y_true)
            pred_parts.append(y_pred)
        y_true = np.concatenate(true_parts)
        y_pred = np.concatenate(pred_parts)
        if len(y_true) != POOLED_TRIALS:
            raise ValueError(
                f"Subject {subject} pooled {len(y_true)} trials, expected "
                f"{POOLED_TRIALS}"
            )

        counts = confusion_matrix(y_true, y_pred, labels=LABEL_IDS)
        row_totals = counts.sum(axis=1)
        if np.any(row_totals == 0):
            raise ValueError(
                f"Subject {subject} has an empty true-label row in the "
                "confusion matrix"
            )
        row_rates = counts / row_totals[:, None]
        recalls = recall_score(
            y_true, y_pred, labels=LABEL_IDS, average=None, zero_division=0
        )
        summaries.append(
            {
                "subject": subject,
                "n_test": int(len(y_true)),
                "counts": counts.astype(int).tolist(),
                "row_rates": row_rates.tolist(),
                "accuracy": float(np.mean(y_true == y_pred)),
                "macro_f1": float(
                    f1_score(
                        y_true,
                        y_pred,
                        labels=LABEL_IDS,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "recall_left": float(recalls[0]),
                "recall_right": float(recalls[1]),
            }
        )
    return summaries


def _cell_text(count: int, rate: float) -> str:
    return f"{count}\n{rate * 100:.1f}%"


def _text_color(rgba: tuple[float, float, float, float]) -> str:
    red, green, blue = rgba[:3]
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "white" if luminance < 0.52 else "black"


def _render_figure(
    spec: FigureSpec, summaries: list[dict[str, Any]], output_dir: Path
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cmap = matplotlib.colormaps.get_cmap("cividis")
    norm = Normalize(vmin=0.0, vmax=1.0)

    fig = plt.figure(figsize=(17.0, 5.0), layout="constrained")
    grid = fig.add_gridspec(2, len(SUBJECTS), height_ratios=(1.0, 0.18))
    matrix_axes = [fig.add_subplot(grid[0, index]) for index in range(5)]
    metric_axes = [fig.add_subplot(grid[1, index]) for index in range(5)]

    image = None
    for ax, metric_ax, summary in zip(matrix_axes, metric_axes, summaries):
        rates = np.asarray(summary["row_rates"], dtype=float)
        counts = np.asarray(summary["counts"], dtype=int)
        image = ax.imshow(rates, cmap=cmap, norm=norm, aspect="equal")
        ax.set_title(f"S{summary['subject']}", fontsize=11, fontweight="bold")
        ax.set_xticks(range(2), LABELS)
        ax.set_yticks(range(2), LABELS)
        ax.set_xlabel("Predicted", fontsize=9, labelpad=2)
        ax.set_ylabel("True", fontsize=9, labelpad=2)
        ax.tick_params(length=0)
        ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="minor", bottom=False, left=False)
        for row_index in range(2):
            for column_index in range(2):
                value = float(rates[row_index, column_index])
                ax.text(
                    column_index,
                    row_index,
                    _cell_text(
                        int(counts[row_index, column_index]),
                        value,
                    ),
                    ha="center",
                    va="center",
                    color=_text_color(cmap(norm(value))),
                    fontsize=9.5,
                    fontweight="bold",
                    linespacing=1.15,
                )
        metric_ax.axis("off")
        metric_ax.text(
            0.5,
            0.5,
            (
                f"Macro-F1 {summary['macro_f1']:.3f}\n"
                f"Recall L {summary['recall_left']:.3f} | "
                f"Recall R {summary['recall_right']:.3f}"
            ),
            ha="center",
            va="center",
            fontsize=8.5,
        )

    assert image is not None
    fig.suptitle(spec.title, x=0.01, ha="left", fontsize=14, fontweight="bold")
    colorbar = fig.colorbar(
        image,
        ax=matrix_axes,
        location="right",
        pad=0.03,
        shrink=0.86,
        ticks=(0.0, 0.25, 0.5, 0.75, 1.0),
    )
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    colorbar.set_label("Row-normalized test proportion", labelpad=10)

    metadata = {
        "Title": spec.title,
        "Author": "BCI MI feature benchmark",
        "Subject": (
            "Pooled five-fold within-subject left-vs-right confusion matrices; "
            "cells show count and row percentage"
        ),
        "Keywords": "BCI, motor imagery, confusion matrix, left-vs-right",
    }
    png_path = output_dir / f"{spec.figure_id}.png"
    pdf_path = output_dir / f"{spec.figure_id}.pdf"
    fig.savefig(png_path, dpi=300, metadata=metadata)
    fig.savefig(pdf_path, metadata=metadata)
    plt.close(fig)
    return {"png": str(png_path.resolve()), "pdf": str(pdf_path.resolve())}


def _write_summary_csv(
    path: Path,
    figure_summaries: Mapping[str, list[dict[str, Any]]],
) -> None:
    fields = (
        "figure_id",
        "subject",
        "n_test",
        "true_left_pred_left",
        "true_left_pred_right",
        "true_right_pred_left",
        "true_right_pred_right",
        "accuracy",
        "macro_f1",
        "recall_left",
        "recall_right",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for figure_id, summaries in figure_summaries.items():
            for summary in summaries:
                counts = summary["counts"]
                writer.writerow(
                    {
                        "figure_id": figure_id,
                        "subject": summary["subject"],
                        "n_test": summary["n_test"],
                        "true_left_pred_left": counts[0][0],
                        "true_left_pred_right": counts[0][1],
                        "true_right_pred_left": counts[1][0],
                        "true_right_pred_right": counts[1][1],
                        "accuracy": f"{summary['accuracy']:.12f}",
                        "macro_f1": f"{summary['macro_f1']:.12f}",
                        "recall_left": f"{summary['recall_left']:.12f}",
                        "recall_right": f"{summary['recall_right']:.12f}",
                    }
                )


def _write_readme(path: Path, manifest: Mapping[str, Any]) -> None:
    lines = [
        "# Left-vs-right pooled confusion matrices",
        "",
        "These four figures were generated directly from saved y_true and "
        "y_pred arrays. For each subject, the five within-subject outer-test "
        "folds are concatenated into one 80-trial evaluation pool. No accuracy "
        "or macro-F1 summary is used to reconstruct a cell.",
        "",
        "Every cell is annotated as:",
        "",
        "- first line: raw test-trial count;",
        "- second line: row-normalized percentage, where the row is the true "
        "class.",
        "",
        "All twenty matrices use the same 0–100% row-normalized color scale. "
        "The text labels remain the authoritative count and percentage "
        "encoding, so interpretation does not depend on color alone.",
        "",
        "The integrated-3 relaxed figure is labeled Relaxed outer-CV "
        "diagnostic. It is not presented as a strict nested estimate. The "
        "V3 old non-nested figure is retained only as the requested historical "
        "diagnostic comparison.",
        "",
        "The V3 nested and old non-nested slides use the paired historical "
        "traceability archives, which reproduce the V3 comparison specified "
        "for this report. The separate corrected v3_authoritative archive is "
        "not substituted for that requested pair.",
        "",
        "Only the left-vs-right task is included. The source task semantics "
        "provide the Left/Right labels; no participant handedness metadata is "
        "used or inferred.",
        "",
        "## Files",
        "",
    ]
    for figure in manifest["figures"]:
        lines.append(
            f"- {figure['figure_id']}.png and "
            f"{figure['figure_id']}.pdf — {figure['title']}"
        )
    lines.extend(
        [
            "- confusion_matrix_summary.csv — pooled counts and metrics.",
            "- confusion_matrix_manifest.json — source hashes, filters, "
            "validation, and rendering provenance.",
            "",
            "The PDFs are vector outputs; the PNGs are 300-DPI raster outputs.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_manifest(
    *,
    output_dir: Path,
    source_metadata: Mapping[str, Any],
    validation_metadata: Mapping[str, Any],
    figures: list[dict[str, Any]],
    summary_csv: Path,
) -> dict[str, Any]:
    return {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "task": "left_right",
        "labels": list(LABELS),
        "subjects": list(SUBJECTS),
        "folds_pooled_per_subject": FOLD_COUNT,
        "trials_per_fold": TRIALS_PER_FOLD,
        "pooled_trials_per_subject": POOLED_TRIALS,
        "aggregation": (
            "Concatenate y_true/y_pred from five within-subject outer-test "
            "fold rows per subject, then compute one 2x2 matrix and metrics."
        ),
        "metrics_from_raw_predictions": True,
        "cell_encoding": "raw count plus true-row percentage",
        "common_color_scale": {
            "normalization": "row-normalized test proportion",
            "vmin": 0.0,
            "vmax": 1.0,
            "colormap": "cividis",
        },
        "source_metadata": source_metadata,
        "integrated_3_validation": validation_metadata,
        "figure_output_dir": str(output_dir.resolve()),
        "summary_csv": str(summary_csv.resolve()),
        "figures": figures,
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "matplotlib": matplotlib.__version__,
            "numpy": np.__version__,
        },
        "scientific_notes": [
            "The V3 C condition is selected as condition == fisher_sbs, "
            "following the V3 result documentation.",
            "The requested V3 nested/non-nested comparison uses the paired "
            "historical traceability archives; the separate corrected "
            "v3_authoritative archive is not substituted.",
            "The integrated-3 relaxed result is a diagnostic and is labeled "
            "Relaxed outer-CV diagnostic.",
            "No 3-class results are included.",
            "No handedness inference or metadata is used.",
        ],
    }


def build_plots(
    *,
    v3_nested_path: Path = DEFAULT_V3_NESTED,
    v3_non_nested_path: Path = DEFAULT_V3_NON_NESTED,
    integrated_3_path: Path = DEFAULT_INTEGRATED_3,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Validate completed prediction archives, render figures, and write provenance."""

    output_dir = output_dir.resolve()
    rows_by_source, source_metadata = _load_sources(
        v3_nested_path=v3_nested_path,
        v3_non_nested_path=v3_non_nested_path,
        integrated_3_path=integrated_3_path,
    )
    integrated_validation_path = integrated_3_path.with_suffix(".validation.json")
    validation_metadata = _load_integrated_validation(
        integrated_validation_path, integrated_3_path
    )

    figure_summaries: dict[str, list[dict[str, Any]]] = {}
    figure_metadata: list[dict[str, Any]] = []
    for spec in FIGURE_SPECS:
        selected = _select_rows(rows_by_source[spec.source_id], spec)
        summaries = _aggregate_subjects(selected, spec.source_type)
        figure_summaries[spec.figure_id] = summaries
        output_files = _render_figure(spec, summaries, output_dir)
        figure_metadata.append(
            {
                "figure_id": spec.figure_id,
                "title": spec.title,
                "source_id": spec.source_id,
                "source_type": spec.source_type,
                "filters": dict(spec.filters),
                "selected_row_count": len(selected),
                "subjects": list(SUBJECTS),
                "outer_folds_per_subject": FOLD_COUNT,
                "output_files": output_files,
            }
        )

    summary_csv = output_dir / "confusion_matrix_summary.csv"
    _write_summary_csv(summary_csv, figure_summaries)
    manifest = _build_manifest(
        output_dir=output_dir,
        source_metadata=source_metadata,
        validation_metadata=validation_metadata,
        figures=figure_metadata,
        summary_csv=summary_csv,
    )
    manifest_path = output_dir / "confusion_matrix_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    readme_path = output_dir / "README.md"
    _write_readme(readme_path, manifest)
    manifest["readme"] = str(readme_path.resolve())
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render pooled L/R confusion matrices from saved predictions."
    )
    parser.add_argument("--v3-nested", type=Path, default=DEFAULT_V3_NESTED)
    parser.add_argument(
        "--v3-non-nested", type=Path, default=DEFAULT_V3_NON_NESTED
    )
    parser.add_argument("--integrated-3", type=Path, default=DEFAULT_INTEGRATED_3)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest = build_plots(
        v3_nested_path=args.v3_nested,
        v3_non_nested_path=args.v3_non_nested,
        integrated_3_path=args.integrated_3,
        output_dir=args.output_dir,
    )
    print(f"Generated {len(manifest['figures'])} figures in {manifest['figure_output_dir']}")
    for figure in manifest["figures"]:
        print(f"- {figure['figure_id']}: {figure['output_files']['png']}")
    print(f"Summary: {manifest['summary_csv']}")
    print(f"Manifest: {args.output_dir.resolve() / 'confusion_matrix_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
