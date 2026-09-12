"""Small adapters that keep family-specific code out of the runner."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bci_mi_benchmark.features.representations import fit_representation
from bci_mi_benchmark.features.sensorimotor_bp import transform as sensorimotor_transform

from .config import (
    COMPOSITE_FAMILIES,
    LEARNED_FAMILIES,
    STATIC_FAMILIES,
    representation_candidates,
)
from .static_cache import family_static_view


@dataclass(frozen=True)
class FamilySpec:
    name: str
    learned: bool
    candidates: tuple[dict, ...]


FAMILY_REGISTRY = {
    family: FamilySpec(
        name=family,
        learned=family in LEARNED_FAMILIES or family in COMPOSITE_FAMILIES,
        candidates=representation_candidates(family),
    )
    for family in STATIC_FAMILIES + LEARNED_FAMILIES + COMPOSITE_FAMILIES
}


def get_family_spec(family: str) -> FamilySpec:
    try:
        return FAMILY_REGISTRY[family]
    except KeyError as exc:
        raise KeyError(f"unknown seven-family family: {family}") from exc


def build_static_views(
    epoch_cache: dict[str, np.ndarray],
    legacy_arrays: dict[str, np.ndarray],
) -> dict[str, tuple[np.ndarray, list[str]]]:
    """Build label-free family views once per worker."""

    channels = tuple(epoch_cache["channel_names"].astype(str).tolist())
    sensorimotor, sensorimotor_names = sensorimotor_transform(
        epoch_cache["X_epochs"], float(epoch_cache["sfreq"][0]), channels
    )
    views = {"sensorimotor_bp": (sensorimotor, list(sensorimotor_names))}
    for family in ("legacy_bp", "coherence", "hfd", "kfd"):
        views[family] = family_static_view(legacy_arrays, family)
    return views


def integrated_static_view(
    static_views: dict[str, tuple[np.ndarray, list[str]]],
    global_indices: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Return the deterministic blocks used by integrated_7.

    Learned CSP/FBCSP blocks are intentionally excluded here because they
    must be fit inside the relevant training scope. The returned static
    blocks are label-free and can be reused for every candidate/model in the
    same worker.
    """

    blocks = []
    names = []
    for family in ("sensorimotor_bp", "legacy_bp", "coherence", "hfd", "kfd"):
        matrix, family_names = static_views[family]
        blocks.append(np.asarray(matrix)[global_indices])
        names.extend(f"{family}::{name}" for name in family_names)
    return np.column_stack(blocks), names


def fit_learned(
    family: str,
    params: dict,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_eval: np.ndarray,
    sfreq: float,
    channel_names,
):
    """Fit one learned representation on X_fit and transform X_eval."""

    fitted, X_fit_features, names = fit_representation(
        family,
        params,
        X_fit,
        y_fit,
        sfreq,
        channel_names,
    )
    X_eval_features, eval_names = fitted.transform(X_eval)
    if list(names) != list(eval_names):
        raise AssertionError("learned representation feature-name order changed")
    return fitted, np.asarray(X_fit_features), np.asarray(X_eval_features), list(names)
