from __future__ import annotations
from collections import defaultdict
import numpy as np

def participant_level_summary(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["analysis"], r["task"], r["model"], r["condition"], int(r["subject"]))].append(r)
    participant = []
    for key, rs in sorted(grouped.items()):
        analysis, task, model, condition, subject = key
        participant.append({
            "analysis": analysis, "task": task, "model": model, "condition": condition, "subject": subject,
            "accuracy": float(np.mean([r["accuracy"] for r in rs])),
            "macro_f1": float(np.mean([r["macro_f1"] for r in rs])),
            "n_outer_rows": len(rs),
        })
    return participant
