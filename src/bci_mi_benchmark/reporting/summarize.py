from __future__ import annotations
from collections import defaultdict
import numpy as np


def participant_level_summary(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[(
            r["feature_family"], r["regime"], r["analysis"], r["task"],
            r["model"], r["condition"], int(r["subject"]),
        )].append(r)
    participant = []
    for key, rs in sorted(grouped.items()):
        family, regime, analysis, task, model, condition, subject = key
        expected = 1 if analysis == "inter_subject" else 5
        if len(rs) != expected:
            raise ValueError(f"participant aggregation expects {expected} rows for {key}, got {len(rs)}")
        participant.append({
            "feature_family": family,
            "regime": regime,
            "analysis": analysis,
            "task": task,
            "model": model,
            "condition": condition,
            "subject": subject,
            "accuracy": float(np.mean([r["accuracy"] for r in rs])),
            "macro_f1": float(np.mean([r["macro_f1"] for r in rs])),
            "n_outer_rows": len(rs),
        })
    return participant


def grand_summary(rows):
    participants = participant_level_summary(rows)
    grouped = defaultdict(list)
    for r in participants:
        grouped[(r["feature_family"], r["regime"], r["analysis"], r["task"], r["model"], r["condition"])].append(r)
    out = []
    for key, rs in sorted(grouped.items()):
        values = np.asarray([r["macro_f1"] for r in rs], dtype=float)
        acc = np.asarray([r["accuracy"] for r in rs], dtype=float)
        out.append({
            "feature_family": key[0], "regime": key[1], "analysis": key[2], "task": key[3],
            "model": key[4], "condition": key[5],
            "participant_count": len(rs),
            "macro_f1_mean": float(values.mean()),
            "macro_f1_sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "accuracy_mean": float(acc.mean()),
            "accuracy_sd": float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
        })
    return out
