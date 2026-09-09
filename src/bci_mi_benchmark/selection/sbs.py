from __future__ import annotations
import numpy as np

def _best_index_smallest_subset(history):
    best = max(step["score"] for step in history)
    tied = [i for i, step in enumerate(history) if np.isclose(step["score"], best, rtol=0, atol=1e-12)]
    # trajectory goes from large to small, so later index is smaller subset
    return tied[-1], best, tied

def sequential_backward_select(X, y, score_subset):
    selected = list(range(X.shape[1]))
    history = [{
        "subset_size": len(selected),
        "selected_indices": selected.copy(),
        "removed_feature": None,
        "score": float(score_subset(selected)),
    }]

    while len(selected) > 1:
        candidate_rows = []
        for position, feature in enumerate(selected):
            subset = selected[:position] + selected[position+1:]
            candidate_rows.append({
                "position": position,
                "removed_feature": int(feature),
                "subset": subset,
                "score": float(score_subset(subset)),
            })
        max_score = max(row["score"] for row in candidate_rows)
        tied = [row for row in candidate_rows if np.isclose(row["score"], max_score, rtol=0, atol=1e-12)]
        # deterministic current feature-order tie break
        chosen = min(tied, key=lambda row: row["position"])
        selected = chosen["subset"]
        history.append({
            "subset_size": len(selected),
            "selected_indices": selected.copy(),
            "removed_feature": chosen["removed_feature"],
            "score": chosen["score"],
            "candidate_tie_count": len(tied),
        })

    best_idx, best_score, tied_best = _best_index_smallest_subset(history)
    return {
        "best_step": int(best_idx),
        "best_score": float(best_score),
        "best_subset": history[best_idx]["selected_indices"],
        "best_subset_size": int(history[best_idx]["subset_size"]),
        "trajectory_tie_count": len(tied_best),
        "tie_rule": "smallest subset among tied trajectory maxima; stable current-order removal tie break",
        "history": history,
    }
