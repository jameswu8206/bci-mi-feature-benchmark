from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib as mpl

# The lab runtime may not include Tk, so keep this generator fully headless.
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np


FAMILY_ORDER = [
    "V3 BP",
    "V3 CSP",
    "V3 FBCSP",
    "Integrated-3",
    "Integrated-7",
]
NEW_FAMILY_ORDER = ["Integrated-3", "Integrated-7"]
MODEL_ORDER = ["KNN", "LDA", "SVM"]
TASK_ORDER = ["rest_left", "rest_right", "left_right", "three_class"]
TASK_LABELS = {
    "rest_left": "Rest vs Left",
    "rest_right": "Rest vs Right",
    "left_right": "Left vs Right",
    "three_class": "3-class",
}
ANALYSIS_ORDER = ["within_subject", "inter_subject"]
ANALYSIS_LABELS = {
    "within_subject": "Within-subject",
    "inter_subject": "Inter-subject / LOPO",
}
REGIME_ORDER = ["strict_nested", "relaxed"]
REGIME_LABELS = {
    "strict_nested": "Strict nested",
    "relaxed": "Relaxed selection",
}

FAMILY_COLORS = {
    "V3 BP": "#56B4E9",
    "V3 CSP": "#E69F00",
    "V3 FBCSP": "#009E73",
    "Integrated-3": "#CC79A7",
    "Integrated-7": "#D55E00",
}
MODEL_COLORS = {"KNN": "#0072B2", "LDA": "#D55E00", "SVM": "#009E73"}
MODEL_MARKERS = {"KNN": "o", "LDA": "s", "SVM": "^"}
SUBJECT_COLORS = {
    1: "#0072B2",
    2: "#D55E00",
    3: "#009E73",
    4: "#CC79A7",
    5: "#E69F00",
}


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.dpi": 120,
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_jsonl(path: Path, source: str) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                row["_source"] = source
                rows.append(row)
    return rows


def load_csv(path: Path, source: str) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["_source"] = source
    return rows


def normalize_result_row(row: dict) -> dict:
    out = dict(row)
    out["subject"] = int(out["subject"])
    out["macro_f1"] = float(out["macro_f1"])
    out["accuracy"] = float(out["accuracy"])
    family = out["feature_family"]
    out["_family"] = {
        "sensorimotor_bp": "V3 BP",
        "csp": "V3 CSP",
        "fbcsp": "V3 FBCSP",
        "integrated_3": "Integrated-3",
        "integrated_7": "Integrated-7",
    }[family]
    return out


def normalize_history_row(row: dict, source: str) -> dict:
    out = dict(row)
    out["_source"] = source
    # The published Integrated-7 history is intentionally flattened and does
    # not repeat the single feature-family label on every row.
    out.setdefault("feature_family", source)
    out["_family"] = {
        "integrated_3": "Integrated-3",
        "integrated_7": "Integrated-7",
    }[out["feature_family"]]
    out["subject"] = int(out["subject"])
    out["score"] = float(out["score"])
    out["subset_size"] = int(out["subset_size"])
    out["step"] = int(out.get("step", out.get("step_index", out.get("step_number", 0))))
    return out


def normalize_subset_row(row: dict, source: str) -> dict:
    out = dict(row)
    out["_source"] = source
    # The published Integrated-7 retained-subset table is likewise flattened.
    out.setdefault("feature_family", source)
    out["_family"] = {
        "integrated_3": "Integrated-3",
        "integrated_7": "Integrated-7",
    }[out["feature_family"]]
    out["subject"] = int(out["subject"])
    out["selected_feature_count"] = int(out["selected_feature_count"])
    return out


def mean_by(rows: Iterable[dict], keys: tuple[str, ...], value: str = "macro_f1") -> dict:
    grouped: dict[tuple, list[float]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(float(row[value]))
    return {key: float(np.mean(values)) for key, values in grouped.items()}


def rows_for(
    rows: Iterable[dict],
    *,
    regime: str | None = None,
    analysis: str | None = None,
    task: str | None = None,
    condition: str | None = None,
    subject: int | None = None,
    sources: set[str] | None = None,
) -> list[dict]:
    out = []
    for row in rows:
        if regime is not None and row["regime"] != regime:
            continue
        if analysis is not None and row["analysis"] != analysis:
            continue
        if task is not None and row["task"] != task:
            continue
        if condition is not None and row["condition"] != condition:
            continue
        if subject is not None and int(row["subject"]) != subject:
            continue
        if sources is not None and row["_source"] not in sources:
            continue
        out.append(row)
    return out


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    png = output_dir / f"{stem}.png"
    pdf = output_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    return [str(png), str(pdf)]


def add_chance(ax: plt.Axes, task: str, *, label: bool = False) -> None:
    chance = 1 / 3 if task == "three_class" else 0.5
    ax.axhline(
        chance,
        color="#555555",
        linestyle=(0, (3, 2)),
        linewidth=1.0,
        label="Nominal chance" if label else None,
        zorder=0,
    )


def family_handles(families: Iterable[str]) -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=FAMILY_COLORS[family],
            markerfacecolor=FAMILY_COLORS[family],
            label=family,
        )
        for family in families
    ]


def model_handles(models: Iterable[str]) -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            marker=MODEL_MARKERS[model],
            linestyle="",
            color=MODEL_COLORS[model],
            markerfacecolor=MODEL_COLORS[model],
            label=model,
        )
        for model in models
    ]


def plot_v3_baseline(v3: list[dict], output_dir: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(10.5, 5.8), layout="constrained")
    offsets = {"within_subject": -0.17, "inter_subject": 0.17}
    scope_colors = {"within_subject": "#0072B2", "inter_subject": "#D55E00"}
    rng = np.random.default_rng(20260915)

    for task_index, task in enumerate(TASK_ORDER):
        for analysis in ANALYSIS_ORDER:
            selected = rows_for(
                v3,
                regime="strict_nested",
                analysis=analysis,
                task=task,
                condition="A",
            )
            cells = mean_by(selected, ("_family", "model"))
            values = [
                cells[(family, model)]
                for family in ["V3 BP", "V3 CSP", "V3 FBCSP"]
                for model in MODEL_ORDER
            ]
            x = task_index + offsets[analysis]
            ax.vlines(
                x,
                min(values),
                max(values),
                color=scope_colors[analysis],
                linewidth=2.2,
                alpha=0.8,
                zorder=2,
            )
            jitter = rng.uniform(-0.055, 0.055, size=len(values))
            ax.scatter(
                x + jitter,
                values,
                s=24,
                color=scope_colors[analysis],
                alpha=0.55,
                edgecolor="white",
                linewidth=0.4,
                zorder=3,
            )
            ax.scatter(
                x,
                np.mean(values),
                marker="D",
                s=58,
                color="black",
                edgecolor="white",
                linewidth=0.7,
                zorder=4,
            )
            chance = 1 / 3 if task == "three_class" else 0.5
            if analysis == "within_subject":
                ax.hlines(
                    chance,
                    task_index - 0.32,
                    task_index + 0.32,
                    color="#777777",
                    linestyle=(0, (3, 2)),
                    linewidth=0.9,
                    zorder=1,
                )

    ax.set(
        xticks=np.arange(len(TASK_ORDER)),
        xticklabels=[TASK_LABELS[task] for task in TASK_ORDER],
        ylabel="Macro-F1",
        ylim=(0.25, 1.0),
        title="V3 baseline: task difficulty and participant transfer\nStrict nested, Condition A",
    )
    ax.grid(axis="y")
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", linestyle="", color="#0072B2", label="Within-subject"),
            Line2D([0], [0], marker="o", linestyle="", color="#D55E00", label="Inter-subject / LOPO"),
            Line2D([0], [0], color="black", marker="D", linestyle="", label="Mean of 9 pipeline cells"),
            Line2D([0], [0], color="#555555", linestyle=(0, (3, 2)), label="Nominal chance"),
        ],
        loc="upper right",
        frameon=False,
        ncol=2,
    )
    return save_figure(fig, output_dir, "01_v3_task_difficulty_and_scope")


def plot_representation_comparison(all_rows: list[dict], output_dir: Path) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), sharey=True, layout="constrained")
    x = np.arange(len(FAMILY_ORDER))
    offsets = {"KNN": -0.18, "LDA": 0.0, "SVM": 0.18}

    for ax, analysis in zip(axes, ANALYSIS_ORDER):
        for model in MODEL_ORDER:
            subset = rows_for(
                all_rows,
                regime="strict_nested",
                analysis=analysis,
                task="left_right",
                condition="A",
            )
            cells = mean_by(subset, ("_family", "model"))
            values = [cells.get((family, model), np.nan) for family in FAMILY_ORDER]
            valid_x = [index for index, value in enumerate(values) if not np.isnan(value)]
            valid_y = [values[index] for index in valid_x]
            ax.plot(
                np.asarray(valid_x) + offsets[model],
                valid_y,
                color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model],
                linewidth=1.2,
                markersize=6.5,
                label=model,
                alpha=0.9,
            )
        add_chance(ax, "left_right", label=analysis == "within_subject")
        ax.set(
            xticks=x,
            xticklabels=FAMILY_ORDER,
            ylim=(0.3, 0.9),
            xlabel="Feature representation",
            title=ANALYSIS_LABELS[analysis],
        )
        ax.grid(axis="y")
        ax.tick_params(axis="x", rotation=22)

    axes[0].set_ylabel("Macro-F1")
    axes[1].legend(frameon=False, title="Model", loc="upper right")
    fig.suptitle(
        "Does the representation solve Left vs Right?\n"
        "Strict nested, Condition A, Left vs Right",
        fontsize=13,
    )
    return save_figure(fig, output_dir, "02_representation_comparison_left_right")


def plot_global_selection_effect(new_rows: list[dict], output_dir: Path) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.8), sharey=True, layout="constrained")
    values_by_scope: dict[str, np.ndarray] = {}
    max_abs = 0.0
    for analysis in ANALYSIS_ORDER:
        selected = rows_for(
            new_rows,
            regime="strict_nested",
            analysis=analysis,
            task="left_right",
        )
        means = mean_by(selected, ("_family", "model", "condition"))
        matrix = np.full((len(NEW_FAMILY_ORDER), len(MODEL_ORDER)), np.nan)
        for i, family in enumerate(NEW_FAMILY_ORDER):
            for j, model in enumerate(MODEL_ORDER):
                matrix[i, j] = means[(family, model, "C")] - means[(family, model, "A")]
        values_by_scope[analysis] = matrix * 100
        max_abs = max(max_abs, float(np.nanmax(np.abs(matrix * 100))))
    max_abs = max(max_abs, 1.0)
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)
    image = None
    for ax, analysis in zip(axes, ANALYSIS_ORDER):
        image = ax.imshow(
            values_by_scope[analysis],
            cmap="RdBu_r",
            norm=norm,
            aspect="auto",
        )
        ax.set(
            xticks=np.arange(len(MODEL_ORDER)),
            xticklabels=MODEL_ORDER,
            yticks=np.arange(len(NEW_FAMILY_ORDER)),
            yticklabels=NEW_FAMILY_ORDER,
            title=ANALYSIS_LABELS[analysis],
            xlabel="Model",
        )
        for i in range(len(NEW_FAMILY_ORDER)):
            for j in range(len(MODEL_ORDER)):
                value = values_by_scope[analysis][i, j]
                ax.text(
                    j,
                    i,
                    f"{value:+.1f}",
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=9,
                )
    axes[0].set_ylabel("Integrated representation")
    fig.colorbar(
        image,
        ax=axes,
        shrink=0.82,
        label="C − A Macro-F1 (percentage points)",
    )
    fig.suptitle(
        "Does direct SBS help Left vs Right?\n"
        "Strict nested; Condition C = direct SBS from A",
        fontsize=13,
    )
    return save_figure(fig, output_dir, "03_global_direct_sbs_effect")


def plot_transfer_scatter(all_rows: list[dict], output_dir: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(7.2, 6.4), layout="constrained")
    subset = rows_for(
        all_rows,
        regime="strict_nested",
        task="left_right",
        condition="A",
    )
    cells = mean_by(subset, ("_family", "model", "analysis"))
    for family in FAMILY_ORDER:
        for model in MODEL_ORDER:
            within = cells.get((family, model, "within_subject"))
            inter = cells.get((family, model, "inter_subject"))
            if within is None or inter is None:
                continue
            ax.scatter(
                within,
                inter,
                s=72,
                color=FAMILY_COLORS[family],
                marker=MODEL_MARKERS[model],
                edgecolor="white",
                linewidth=0.7,
                zorder=3,
            )
    limits = (0.3, 0.9)
    ax.plot(limits, limits, color="#555555", linestyle=(0, (4, 3)), linewidth=1.0, label="Equal within/inter")
    ax.axvline(0.5, color="#AAAAAA", linestyle=":", linewidth=0.9)
    ax.axhline(0.5, color="#AAAAAA", linestyle=":", linewidth=0.9)
    ax.set(
        xlim=limits,
        ylim=limits,
        xlabel="Within-subject Macro-F1",
        ylabel="Inter-subject / LOPO Macro-F1",
        title="Participant-transfer gap\nStrict nested, Condition A, Left vs Right",
    )
    ax.grid(True)
    family_legend = ax.legend(
        handles=family_handles(FAMILY_ORDER),
        title="Representation",
        frameon=False,
        loc="upper left",
    )
    ax.add_artist(family_legend)
    ax.legend(
        handles=model_handles(MODEL_ORDER)
        + [Line2D([0], [0], color="#555555", linestyle=(0, (4, 3)), label="Equal within/inter")],
        title="Model",
        frameon=False,
        loc="lower right",
    )
    return save_figure(fig, output_dir, "04_within_vs_inter_transfer")


def plot_participant_variability(new_rows: list[dict], output_dir: Path) -> list[str]:
    fig, axes = plt.subplots(1, 3, figsize=(12.3, 4.7), sharey=True, layout="constrained")
    subset = rows_for(
        new_rows,
        regime="strict_nested",
        analysis="within_subject",
        task="left_right",
        condition="A",
    )
    cells = mean_by(subset, ("_family", "model", "subject"))
    x = np.arange(len(NEW_FAMILY_ORDER))
    for ax, model in zip(axes, MODEL_ORDER):
        for subject in range(1, 6):
            values = [cells.get((family, model, subject), np.nan) for family in NEW_FAMILY_ORDER]
            ax.plot(
                x,
                values,
                color=SUBJECT_COLORS[subject],
                marker="o",
                linewidth=1.5,
                markersize=5.5,
                label=f"S{subject}",
            )
        add_chance(ax, "left_right", label=model == "KNN")
        ax.set(
            xticks=x,
            xticklabels=NEW_FAMILY_ORDER,
            ylim=(0.3, 0.9),
            xlabel="Integrated representation",
            title=model,
        )
        ax.grid(axis="y")
    axes[0].set_ylabel("Macro-F1")
    axes[-1].legend(frameon=False, title="Participant", loc="upper right")
    fig.suptitle(
        "Participant variability in Left vs Right\n"
        "Within-subject, strict nested, Condition A",
        fontsize=13,
    )
    return save_figure(fig, output_dir, "05_participant_variability_s1_s5")


def plot_s2_nested_vs_relaxed(new_rows: list[dict], output_dir: Path) -> list[str]:
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10.1, 7.2),
        sharey=True,
        layout="constrained",
    )
    subset = rows_for(
        new_rows,
        task="left_right",
        condition="A",
        subject=2,
    )
    cells = mean_by(subset, ("_family", "analysis", "regime", "model"))
    x = np.arange(len(REGIME_ORDER))
    for row_index, analysis in enumerate(ANALYSIS_ORDER):
        for col_index, family in enumerate(NEW_FAMILY_ORDER):
            ax = axes[row_index, col_index]
            for model in MODEL_ORDER:
                values = [
                    cells.get((family, analysis, regime, model), np.nan)
                    for regime in REGIME_ORDER
                ]
                ax.plot(
                    x,
                    values,
                    color=MODEL_COLORS[model],
                    marker=MODEL_MARKERS[model],
                    linewidth=1.4,
                    markersize=5.5,
                    label=model,
                )
            add_chance(ax, "left_right", label=False)
            scope_label = (
                "S2 within-subject"
                if analysis == "within_subject"
                else "S2 held-out inter-subject / LOPO"
            )
            ax.set(
                xticks=x,
                xticklabels=[REGIME_LABELS[regime] for regime in REGIME_ORDER],
                ylim=(0.3, 0.95),
                title=f"{family} | {scope_label}",
            )
            ax.tick_params(axis="x", rotation=20)
            ax.grid(axis="y")
            if row_index == 1:
                ax.set_xlabel("Evaluation protocol")
    axes[0, 0].set_ylabel("Macro-F1")
    axes[1, 0].set_ylabel("Macro-F1")
    axes[0, 1].legend(frameon=False, title="Model", loc="upper right")
    fig.suptitle(
        "S2: strict nested vs relaxed selection\n"
        "Condition A, Left vs Right",
        fontsize=13,
    )
    return save_figure(fig, output_dir, "06_s2_nested_vs_relaxed")


def plot_s2_selection_effect(new_rows: list[dict], output_dir: Path) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.9), sharey=True, layout="constrained")
    subset = rows_for(
        new_rows,
        regime="strict_nested",
        task="left_right",
        subject=2,
    )
    cells = mean_by(subset, ("_family", "analysis", "model", "condition"))
    x = np.arange(len(NEW_FAMILY_ORDER))
    width = 0.23
    for ax, analysis in zip(axes, ANALYSIS_ORDER):
        for model_index, model in enumerate(MODEL_ORDER):
            deltas = []
            for family in NEW_FAMILY_ORDER:
                values = cells[(family, analysis, model, "C")] - cells[(family, analysis, model, "A")]
                deltas.append(values * 100)
            ax.bar(
                x + (model_index - 1) * width,
                deltas,
                width=width,
                color=MODEL_COLORS[model],
                label=model,
            )
        ax.axhline(0, color="#333333", linewidth=0.9)
        ax.set(
            xticks=x,
            xticklabels=NEW_FAMILY_ORDER,
            xlabel="Integrated representation",
            title=(
                "S2 within-subject"
                if analysis == "within_subject"
                else "S2 held-out inter-subject / LOPO"
            ),
        )
        ax.grid(axis="y")
    axes[0].set_ylabel("C − A Macro-F1 (percentage points)")
    axes[1].legend(frameon=False, title="Model", loc="upper right")
    fig.suptitle(
        "S2: direct SBS effect on Left vs Right\n"
        "Strict nested; Condition C = direct SBS from A",
        fontsize=13,
    )
    return save_figure(fig, output_dir, "07_s2_direct_sbs_effect")


def plot_s2_sbs_diagnostic(
    history_rows: list[dict],
    subset_rows: list[dict],
    output_dir: Path,
) -> list[str]:
    fig = plt.figure(figsize=(12.5, 8.0), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[2.3, 1.0])
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    bottom = fig.add_subplot(grid[1, :])

    selected_history = [
        row
        for row in history_rows
        if row["regime"] == "strict_nested"
        and row["analysis"] == "within_subject"
        and row["task"] == "left_right"
        and row["condition"] == "C"
        and row["subject"] == 2
    ]
    for ax, model in zip(axes, MODEL_ORDER):
        for family in NEW_FAMILY_ORDER:
            trajectories: dict[str, list[dict]] = defaultdict(list)
            for row in selected_history:
                if row["_family"] == family and row["model"] == model:
                    trajectories[str(row["outer_fold"])].append(row)
            by_subset: dict[int, list[float]] = defaultdict(list)
            for trajectory in trajectories.values():
                ordered = sorted(trajectory, key=lambda row: row["step"])
                if not ordered:
                    continue
                ax.plot(
                    [row["subset_size"] for row in ordered],
                    [row["score"] for row in ordered],
                    color=FAMILY_COLORS[family],
                    linewidth=0.8,
                    alpha=0.24,
                )
                for row in ordered:
                    by_subset[row["subset_size"]].append(row["score"])
            if by_subset:
                sizes = sorted(by_subset, reverse=True)
                medians = [float(np.median(by_subset[size])) for size in sizes]
                ax.plot(
                    sizes,
                    medians,
                    color=FAMILY_COLORS[family],
                    linewidth=2.4,
                    label=family,
                )
        ax.set(
            xlabel="Retained feature count (SBS: A → 1)",
            ylabel="Inner selection Macro-F1",
            title=model,
            ylim=(0.25, 1.02),
        )
        ax.invert_xaxis()
        ax.grid(axis="y")
    axes[-1].legend(frameon=False, loc="lower left")

    selected_subsets = [
        row
        for row in subset_rows
        if row["regime"] == "strict_nested"
        and row["analysis"] == "within_subject"
        and row["task"] == "left_right"
        and row["condition"] == "C"
        and row["subject"] == 2
    ]
    x_positions = {family: index for index, family in enumerate(NEW_FAMILY_ORDER)}
    for model_index, model in enumerate(MODEL_ORDER):
        for family in NEW_FAMILY_ORDER:
            values = [
                row["selected_feature_count"]
                for row in selected_subsets
                if row["_family"] == family and row["model"] == model
            ]
            if not values:
                continue
            x = x_positions[family] + (model_index - 1) * 0.16
            jitter = np.linspace(-0.04, 0.04, len(values))
            bottom.scatter(
                np.full(len(values), x) + jitter,
                values,
                color=MODEL_COLORS[model],
                marker=MODEL_MARKERS[model],
                s=34,
                alpha=0.8,
                edgecolor="white",
                linewidth=0.4,
            )
            bottom.scatter(
                x,
                np.mean(values),
                color=MODEL_COLORS[model],
                marker="D",
                s=48,
                edgecolor="black",
                linewidth=0.5,
                zorder=3,
            )
    bottom.set(
        xticks=np.arange(len(NEW_FAMILY_ORDER)),
        xticklabels=NEW_FAMILY_ORDER,
        xlabel="Integrated representation",
        ylabel="Final C subset size",
        title="Retained subset size across S2 within-subject C folds",
    )
    bottom.grid(axis="y")
    bottom.legend(handles=model_handles(MODEL_ORDER), title="Model", frameon=False, ncol=3)
    fig.suptitle(
        "S2 SBS diagnostic: trajectory and retained subset\n"
        "Strict nested, within-subject, Left vs Right, Condition C",
        fontsize=13,
    )
    return save_figure(fig, output_dir, "08_s2_sbs_trajectory_and_subset")


def load_all_sources(repo_root: Path) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict]]:
    v3_path = repo_root / "results" / "full_matrix" / "all_families_opt.jsonl"
    int3_path = repo_root / "results" / "integrated_3_bundled" / "all_conditions_opt.jsonl"
    int7_path = (
        repo_root
        / "results"
        / "seven_family_ac_v2_roi13_backbone19_legacy4"
        / "published"
        / "all_results_flat.csv"
    )
    int3_history_path = repo_root / "results" / "integrated_3_bundled" / "sbs_history_by_step.csv"
    int7_history_path = (
        repo_root
        / "results"
        / "seven_family_ac_v2_roi13_backbone19_legacy4"
        / "published"
        / "sbs_history.csv"
    )
    int3_subset_path = repo_root / "results" / "integrated_3_bundled" / "retained_subsets.csv"
    int7_subset_path = (
        repo_root
        / "results"
        / "seven_family_ac_v2_roi13_backbone19_legacy4"
        / "published"
        / "retained_subsets.csv"
    )

    v3 = [normalize_result_row(row) for row in load_jsonl(v3_path, "v3")]
    int3 = [normalize_result_row(row) for row in load_jsonl(int3_path, "integrated_3")]
    int7 = [normalize_result_row(row) for row in load_csv(int7_path, "integrated_7")]
    history = [
        normalize_history_row(row, "integrated_3")
        for row in load_csv(int3_history_path, "integrated_3")
    ] + [
        normalize_history_row(row, "integrated_7")
        for row in load_csv(int7_history_path, "integrated_7")
    ]
    subsets = [
        normalize_subset_row(row, "integrated_3")
        for row in load_csv(int3_subset_path, "integrated_3")
    ] + [
        normalize_subset_row(row, "integrated_7")
        for row in load_csv(int7_subset_path, "integrated_7")
    ]
    if len(v3) != 4320:
        raise ValueError(f"V3 row count mismatch: {len(v3)}")
    if len(int3) != 1440:
        raise ValueError(f"Integrated-3 row count mismatch: {len(int3)}")
    if len(int7) != 1440:
        raise ValueError(f"Integrated-7 row count mismatch: {len(int7)}")
    if not history or not subsets:
        raise ValueError("SBS history or retained-subset data is empty")
    return v3, int3, int7, history, subsets


def write_manifest(
    output_dir: Path,
    repo_root: Path,
    output_paths: list[str],
    counts: dict[str, int],
) -> None:
    manifest = {
        "figure_set": "final_synthesis_plan",
        "metric": "macro_f1",
        "figure_count": 8,
        "sources": {
            "v3": "results/full_matrix/all_families_opt.jsonl",
            "integrated_3": "results/integrated_3_bundled/all_conditions_opt.jsonl",
            "integrated_7": (
                "results/seven_family_ac_v2_roi13_backbone19_legacy4/"
                "published/all_results_flat.csv"
            ),
            "integrated_3_sbs": "results/integrated_3_bundled/sbs_history_by_step.csv",
            "integrated_7_sbs": (
                "results/seven_family_ac_v2_roi13_backbone19_legacy4/"
                "published/sbs_history.csv"
            ),
        },
        "filters": {
            "primary_metric": "Macro-F1",
            "baseline": "V3 strict_nested Condition A",
            "representation_comparison": "Left vs Right, strict_nested Condition A",
            "direct_sbs_comparison": "new Integrated-3/Integrated-7 only; C minus A",
            "participant_case": "S2 shown as participant-level case study, not population claim",
            "sbs_diagnostic": "S2 within_subject strict_nested Left vs Right Condition C",
        },
        "source_row_counts": counts,
        "outputs": [Path(path).name for path in output_paths],
    }
    (output_dir / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


def generate(repo_root: Path, output_dir: Path) -> list[str]:
    configure_matplotlib()
    v3, int3, int7, history, subsets = load_all_sources(repo_root)
    all_rows = v3 + int3 + int7
    new_rows = int3 + int7
    output_paths: list[str] = []
    output_paths += plot_v3_baseline(v3, output_dir)
    output_paths += plot_representation_comparison(all_rows, output_dir)
    output_paths += plot_global_selection_effect(new_rows, output_dir)
    output_paths += plot_transfer_scatter(all_rows, output_dir)
    output_paths += plot_participant_variability(new_rows, output_dir)
    output_paths += plot_s2_nested_vs_relaxed(new_rows, output_dir)
    output_paths += plot_s2_selection_effect(new_rows, output_dir)
    output_paths += plot_s2_sbs_diagnostic(history, subsets, output_dir)
    write_manifest(
        output_dir,
        repo_root,
        output_paths,
        {
            "v3_results": len(v3),
            "integrated_3_results": len(int3),
            "integrated_7_results": len(int7),
            "combined_sbs_history": len(history),
            "combined_retained_subsets": len(subsets),
        },
    )
    return output_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the eight figures defined by the final synthesis plan."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("figures") / "synthesis",
    )
    args = parser.parse_args()
    paths = generate(args.repo_root.resolve(), args.output_dir.resolve())
    print(json.dumps({"status": "PASS", "outputs": paths}, indent=2))


if __name__ == "__main__":
    main()
