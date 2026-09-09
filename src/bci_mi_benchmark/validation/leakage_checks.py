from __future__ import annotations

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
