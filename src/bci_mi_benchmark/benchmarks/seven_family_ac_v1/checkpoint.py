"""Crash-safe checkpoints and the exact resumable SBS trajectory."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


def atomic_write_json(path: str | Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class ExclusiveRunLock:
    """One-process lock; an existing lock is never removed automatically."""

    def __init__(self, path: str | Path, metadata: dict):
        self.path = Path(path)
        self.metadata = dict(metadata)
        self._acquired = False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.metadata, indent=2, sort_keys=True) + "\n"
        try:
            descriptor = os.open(
                self.path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
        except FileExistsError as exc:
            raise RuntimeError(
                f"active or stale benchmark lock exists: {self.path}; inspect it before resuming"
            ) from exc
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            raise
        self._acquired = True
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self._acquired:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
        return False


def _best_index_smallest_subset(history):
    best = max(float(step["score"]) for step in history)
    tied = [
        index
        for index, step in enumerate(history)
        if np.isclose(float(step["score"]), best, rtol=0, atol=1e-12)
    ]
    return tied[-1], best, tied


def _sbs_state(metadata, selected, history, completed=False):
    best_index, best_score, tied = _best_index_smallest_subset(history)
    return {
        "schema_version": 1,
        "metadata": metadata,
        "completed": bool(completed),
        "current_selected_indices": list(map(int, selected)),
        "completed_subset_size": int(len(selected)),
        "history": history,
        "current_best_step": int(best_index),
        "current_best_score": float(best_score),
        "current_best_subset": history[best_index]["selected_indices"],
        "trajectory_tie_count": int(len(tied)),
    }


def _write_sbs_state(path, metadata, selected, history, completed=False):
    if path is not None:
        atomic_write_json(path, _sbs_state(metadata, selected, history, completed))


def sequential_backward_select_checkpointed(
    feature_count: int,
    score_subset,
    *,
    checkpoint_path: str | Path | None = None,
    metadata: dict | None = None,
) -> dict:
    """Run exact SBS from all features to one and resume at completed steps.

    A crash in a candidate-removal step repeats that step; a completed step is
    never recomputed.  The score callback is the scientific selection metric
    and is therefore unchanged by checkpointing.
    """

    if int(feature_count) < 1:
        raise ValueError("SBS requires at least one feature")
    feature_count = int(feature_count)
    path = Path(checkpoint_path) if checkpoint_path is not None else None
    metadata = dict(metadata or {})
    selected = list(range(feature_count))
    history = []
    if path is not None and path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("metadata") != metadata:
            raise ValueError(f"SBS checkpoint metadata mismatch: {path}")
        history = list(state.get("history", []))
        if not history:
            raise ValueError(f"SBS checkpoint has no history: {path}")
        selected = list(map(int, state["current_selected_indices"]))
        sizes = [int(step["subset_size"]) for step in history]
        if sizes != list(range(feature_count, len(selected) - 1, -1)):
            raise ValueError(f"SBS checkpoint trajectory is not contiguous: {path}")
        if state.get("completed"):
            return {
                "best_step": int(state["current_best_step"]),
                "best_score": float(state["current_best_score"]),
                "best_subset": list(map(int, state["current_best_subset"])),
                "best_subset_size": int(len(state["current_best_subset"])),
                "trajectory_tie_count": int(state["trajectory_tie_count"]),
                "tie_rule": "smallest subset among tied trajectory maxima; stable current-order removal tie break",
                "history": history,
            }
    else:
        score = float(score_subset(selected))
        history = [{
            "subset_size": feature_count,
            "selected_indices": selected.copy(),
            "removed_feature": None,
            "score": score,
        }]
        _write_sbs_state(path, metadata, selected, history)

    while len(selected) > 1:
        candidate_rows = []
        for position, feature in enumerate(selected):
            subset = selected[:position] + selected[position + 1:]
            candidate_rows.append({
                "position": position,
                "removed_feature": int(feature),
                "subset": subset,
                "score": float(score_subset(subset)),
            })
        max_score = max(row["score"] for row in candidate_rows)
        tied = [
            row for row in candidate_rows
            if np.isclose(row["score"], max_score, rtol=0, atol=1e-12)
        ]
        chosen = min(tied, key=lambda row: row["position"])
        selected = list(chosen["subset"])
        history.append({
            "subset_size": len(selected),
            "selected_indices": selected.copy(),
            "removed_feature": int(chosen["removed_feature"]),
            "score": float(chosen["score"]),
            "candidate_tie_count": len(tied),
        })
        _write_sbs_state(path, metadata, selected, history)

    best_step, best_score, tied_best = _best_index_smallest_subset(history)
    result = {
        "best_step": int(best_step),
        "best_score": float(best_score),
        "best_subset": list(map(int, history[best_step]["selected_indices"])),
        "best_subset_size": int(history[best_step]["subset_size"]),
        "trajectory_tie_count": len(tied_best),
        "tie_rule": "smallest subset among tied trajectory maxima; stable current-order removal tie break",
        "history": history,
    }
    _write_sbs_state(path, metadata, selected, history, completed=True)
    return result
