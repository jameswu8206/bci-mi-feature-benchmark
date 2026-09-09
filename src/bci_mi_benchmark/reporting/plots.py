from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from bci_mi_benchmark.data.provenance import sha256_file
from bci_mi_benchmark.evaluation.tasks import task_chance
from bci_mi_benchmark.reporting.summarize import participant_level_summary
from bci_mi_benchmark.validation.result_validation import read_jsonl


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _mean_by(rows, keys):
    grouped = defaultdict(list)
    for r in rows:
        grouped[tuple(r[k] for k in keys)].append(float(r["macro_f1"]))
    return {k: float(np.mean(v)) for k, v in grouped.items()}


def chance_line(ax, task):
    ax.axhline(task_chance(task), linestyle="--", linewidth=1)


def plot_feature_family_comparison(rows, path):
    rows = [r for r in participant_level_summary(rows) if r["task"] == "left_right" and r["regime"] == "strict_nested"]
    grouped = _mean_by(rows, ["feature_family", "analysis"])
    labels = sorted(grouped)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(np.arange(len(labels)), [grouped[k] for k in labels])
    ax.set_xticks(np.arange(len(labels)), [f"{a}\n{b}" for a, b in labels], rotation=25, ha="right")
    ax.set_ylabel("Participant-aggregated Macro-F1")
    ax.set_title("Left vs Right: feature-family comparison (strict nested)")
    chance_line(ax, "left_right")
    ax.set_ylim(0, 1)
    _save(fig, path)


def plot_nested_vs_relaxed(rows, path):
    p = participant_level_summary(rows)
    grouped = _mean_by(p, ["regime", "analysis"])
    labels = sorted(grouped)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(np.arange(len(labels)), [grouped[k] for k in labels])
    ax.set_xticks(np.arange(len(labels)), [f"{a}\n{b}" for a, b in labels], rotation=20, ha="right")
    ax.set_ylabel("Mean participant Macro-F1")
    ax.set_title("Strict nested vs relaxed")
    ax.set_ylim(0, 1)
    _save(fig, path)


def plot_within_vs_inter(rows, path):
    p = participant_level_summary(rows)
    grouped = _mean_by(p, ["analysis", "task"])
    labels = sorted(grouped)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(np.arange(len(labels)), [grouped[k] for k in labels])
    ax.set_xticks(np.arange(len(labels)), [f"{a}\n{b}" for a, b in labels], rotation=25, ha="right")
    ax.set_ylabel("Mean participant Macro-F1")
    ax.set_title("Within-subject vs inter-subject/LOPO")
    ax.set_ylim(0, 1)
    _save(fig, path)


def plot_participant_performance(rows, path):
    p = [r for r in participant_level_summary(rows) if r["task"] == "left_right" and r["regime"] == "strict_nested"]
    grouped = defaultdict(list)
    for r in p:
        grouped[int(r["subject"])].append(float(r["macro_f1"]))
    subjects = sorted(grouped)
    values = [float(np.mean(grouped[s])) for s in subjects]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(subjects, values)
    ax.plot(subjects, values, linewidth=1)
    ax.set_xticks(subjects)
    ax.set_xlabel("Participant")
    ax.set_ylabel("Mean Macro-F1")
    ax.set_title("Participant performance: Left vs Right, strict nested")
    chance_line(ax, "left_right")
    ax.set_ylim(0, 1)
    _save(fig, path)


def plot_condition_comparison(rows, path):
    p = participant_level_summary(rows)
    grouped = _mean_by(p, ["condition", "feature_family"])
    labels = sorted(grouped)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(np.arange(len(labels)), [grouped[k] for k in labels])
    ax.set_xticks(np.arange(len(labels)), [f"{a}\n{b}" for a, b in labels], rotation=20, ha="right")
    ax.set_ylabel("Mean participant Macro-F1")
    ax.set_title("Condition A vs direct SBS Condition C")
    ax.set_ylim(0, 1)
    _save(fig, path)


def plot_selected_subset_sizes(rows, path):
    c_rows = [r for r in rows if r["condition"] == "C"]
    grouped = defaultdict(list)
    for r in c_rows:
        grouped[r["feature_family"]].append(int(r["selected_feature_count"]))
    labels = sorted(grouped)
    values = [float(np.mean(grouped[k])) for k in labels]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(np.arange(len(labels)), values)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=15, ha="right")
    ax.set_ylabel("Mean selected feature count")
    ax.set_title("Direct SBS selected subset size")
    _save(fig, path)


def plot_sbs_trajectories(rows, path, max_trajectories=80):
    c_rows = [r for r in rows if r["condition"] == "C" and r.get("sbs")]
    fig, ax = plt.subplots(figsize=(8, 5))
    for row in c_rows[:max_trajectories]:
        hist = row["sbs"]["history"]
        ax.plot([h["subset_size"] for h in hist], [h["score"] for h in hist], linewidth=0.7, alpha=0.35)
    ax.set_xlabel("Subset size")
    ax.set_ylabel("Selection Macro-F1")
    ax.set_title("SBS selection trajectories (sampled)")
    ax.invert_xaxis()
    ax.set_ylim(0, 1)
    _save(fig, path)


def plot_relaxed_saturation(rows, path):
    relaxed = [r for r in rows if r["regime"] == "relaxed"]
    grouped = defaultdict(lambda: {"rows": 0, "saturated": 0, "ties": []})
    for r in relaxed:
        g = grouped[r["feature_family"]]
        g["rows"] += 1
        g["saturated"] += int(bool(r["relaxed_selection_saturated"]))
        sbs_ties = 0
        if r.get("sbs"):
            sbs_ties = int(r["sbs"].get("trajectory_tie_count", 0)) + sum(
                max(0, int(step.get("candidate_tie_count", 1)) - 1) for step in r["sbs"].get("history", [])
            )
        g["ties"].append(int(r["configuration_tie_count"]) + sbs_ties)
    labels = sorted(grouped)
    saturation = [grouped[k]["saturated"] / grouped[k]["rows"] for k in labels]
    ties = [float(np.mean(grouped[k]["ties"])) for k in labels]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(labels))
    width = 0.35
    ax.bar(x - width / 2, saturation, width=width, label="saturation fraction")
    ax.bar(x + width / 2, ties, width=width, label="mean config tie count")
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_title("Relaxed-regime saturation and ties")
    ax.legend()
    _save(fig, path)


def generate_validated_plots(results_jsonl: str | Path, validation_json: str | Path, output_dir: str | Path):
    validation = json.loads(Path(validation_json).read_text(encoding="utf-8"))
    if validation.get("status") != "PASS":
        raise ValueError("plots require a PASS validation report")
    actual_sha = sha256_file(results_jsonl)
    if validation.get("results_file_sha256") != actual_sha:
        raise ValueError("validation report does not match results file SHA")
    rows = read_jsonl(results_jsonl)
    out = Path(output_dir)
    functions = [
        (plot_feature_family_comparison, "feature_family_comparison.png"),
        (plot_nested_vs_relaxed, "nested_vs_relaxed.png"),
        (plot_within_vs_inter, "within_vs_inter.png"),
        (plot_participant_performance, "participant_performance.png"),
        (plot_condition_comparison, "condition_A_vs_C.png"),
        (plot_selected_subset_sizes, "selected_subset_sizes.png"),
        (plot_sbs_trajectories, "sbs_trajectories.png"),
        (plot_relaxed_saturation, "relaxed_saturation_ties.png"),
    ]
    for fn, filename in functions:
        fn(rows, out / filename)
    return [str(out / filename) for _, filename in functions]


def main():
    parser = argparse.ArgumentParser(description="Generate scientific Matplotlib plots from validated saved results only.")
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    files = generate_validated_plots(args.results, args.validation, args.output_dir)
    print(json.dumps({"status": "PASS", "plots": files}, indent=2))


if __name__ == "__main__":
    main()
