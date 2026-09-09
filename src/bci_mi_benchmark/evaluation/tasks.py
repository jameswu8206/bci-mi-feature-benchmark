from __future__ import annotations
import numpy as np
from bci_mi_benchmark.constants import TRIGGER_REST, TRIGGER_LEFT, TRIGGER_RIGHT

TASK_LABELS = {
    "left_right": (TRIGGER_LEFT, TRIGGER_RIGHT),
    "rest_left": (TRIGGER_REST, TRIGGER_LEFT),
    "rest_right": (TRIGGER_REST, TRIGGER_RIGHT),
    "three_class": (TRIGGER_REST, TRIGGER_LEFT, TRIGGER_RIGHT),
}


def filter_indices_for_task(indices: np.ndarray, y: np.ndarray, task: str) -> np.ndarray:
    labels = TASK_LABELS[task]
    indices = np.asarray(indices, dtype=int)
    return indices[np.isin(y[indices], labels)]


def task_chance(task: str) -> float:
    return 1.0 / len(TASK_LABELS[task])
