from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import numpy as np


def assert_disjoint(train_indices, test_indices):
    overlap = set(map(int, train_indices)) & set(map(int, test_indices))
    if overlap:
        raise AssertionError(f"train/test overlap: {sorted(overlap)[:10]}")


def assert_fit_scope(fit_indices, allowed_training_indices, forbidden_test_indices):
    fit = set(map(int, fit_indices))
    allowed = set(map(int, allowed_training_indices))
    forbidden = set(map(int, forbidden_test_indices))
    if not fit <= allowed:
        raise AssertionError("learned transform fit outside allowed training indices")
    if fit & forbidden:
        raise AssertionError("outer-test samples influenced a learned transform")


def index_sha256(indices) -> str:
    arr = np.asarray(indices, dtype=np.int64)
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


@dataclass
class FitScopeAudit:
    """Aggregate learned-transform fit scopes without logging repeated candidate fits verbosely."""
    records: dict = field(default_factory=dict)

    def record(self, phase: str, fit_indices, allowed_training_indices, forbidden_test_indices):
        fit_indices = np.asarray(fit_indices, dtype=int)
        allowed = np.asarray(allowed_training_indices, dtype=int)
        forbidden = np.asarray(forbidden_test_indices, dtype=int)
        assert_fit_scope(fit_indices, allowed, forbidden)
        key = (phase, index_sha256(fit_indices), index_sha256(allowed), index_sha256(forbidden))
        if key not in self.records:
            self.records[key] = {
                "phase": phase,
                "fit_indices": fit_indices.tolist(),
                "fit_indices_sha256": key[1],
                "allowed_training_indices_sha256": key[2],
                "forbidden_test_indices_sha256": key[3],
                "fit_count": 0,
            }
        self.records[key]["fit_count"] += 1

    def as_list(self):
        return list(self.records.values())
