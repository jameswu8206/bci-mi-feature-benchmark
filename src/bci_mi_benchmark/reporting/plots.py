from __future__ import annotations
import matplotlib.pyplot as plt

def chance_line(ax, task):
    ax.axhline(1/3 if task == "three_class" else 0.5, linestyle="--", linewidth=1)

def save_left_right_participant_plot(values, path):
    fig, ax = plt.subplots(figsize=(7,4))
    for x, row in enumerate(values):
        ax.scatter(x, row["macro_f1"])
    chance_line(ax, "left_right")
    ax.set_ylabel("Macro-F1")
    ax.set_xlabel("Participant result")
    ax.set_ylim(0,1)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
