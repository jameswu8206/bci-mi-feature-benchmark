"""Frozen protocol for the integrated-only seven-component A/C benchmark.

This module deliberately contains no third condition, no preliminary
feature-ranking stage, and no standalone family result rows. The seven named
families are component blocks inside one ``integrated_7`` representation.
Condition C is paired with A inside one outer split.

The coherence block is a fixed, project-compatible 13-channel ROI projected
onto the verified 29-channel cache; no labels or previous SBS output are used
to choose individual pairs or bands.
"""

from __future__ import annotations

from bci_mi_benchmark.features.representations import REPRESENTATION_CANDIDATES

BENCHMARK_ID = "integrated_7_roi13_legacy6_v1"

COMPONENT_FAMILIES = (
    "sensorimotor_bp",
    "csp",
    "fbcsp",
    "legacy_bp",
    "coherence",
    "hfd",
    "kfd",
)

# Production deliberately enumerates only the combined representation. The
# component family names remain available to the registry and integrated
# feature builder, but they are not standalone benchmark rows in this study.
FAMILIES = (
    "integrated_7",
)
CONDITIONS = ("A", "C")
MODELS = ("KNN", "LDA", "SVM")
TASKS = ("left_right", "rest_left", "rest_right", "three_class")
REGIMES = ("strict_nested", "relaxed")
ANALYSES = ("inter_subject", "within_subject")

STATIC_FAMILIES = ("sensorimotor_bp", "legacy_bp", "coherence", "hfd", "kfd")
LEARNED_FAMILIES = ("csp", "fbcsp")
COMPOSITE_FAMILIES = ("integrated_7",)

COHERENCE_CHANNELS = (
    "F3",
    "F4",
    "FC3",
    "FCz",
    "FC4",
    "C3",
    "C4",
    "CP3",
    "CPz",
    "CP4",
    "P3",
    "Pz",
    "P4",
)
COHERENCE_BANDS = (
    ("delta", 1.0, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta_low", 13.0, 20.0),
    ("beta_high", 20.0, 30.0),
    ("gamma", 30.0, 45.0),
)
COHERENCE_PAIR_COUNT = len(COHERENCE_CHANNELS) * (len(COHERENCE_CHANNELS) - 1) // 2
COHERENCE_FEATURE_COUNT = COHERENCE_PAIR_COUNT * len(COHERENCE_BANDS)

INTEGRATED_REPRESENTATION_CANDIDATES = tuple(
    {
        "csp_n_components": csp_n,
        "fbcsp_n_components": fbcsp_n,
    }
    for csp_n in (4, 6, 8)
    for fbcsp_n in (4, 6, 8)
)

OUTER_SPLITS = {"inter_subject": 5, "within_subject": 25}
EXPECTED_ROWS = 1440
# One cell is one A/C-paired configuration. The emitted result rows contain
# two condition rows per cell, so the condition-specific row-cell count is
# exposed separately for audit clarity.
EXPECTED_CELLS = len(FAMILIES) * len(REGIMES) * len(ANALYSES) * len(TASKS) * len(MODELS)
EXPECTED_RESULT_CELLS = EXPECTED_CELLS * len(CONDITIONS)
SBS_FULL_TRAJECTORY = True
SELECTION_TOLERANCE = 1e-12

# One A/C-paired configuration is a family x regime x analysis x task x model
# cell. Inter-subject contributes five outer rows and within-subject 25.
EXPECTED_ROW_ARITHMETIC = (
    sum(
        len(FAMILIES)
        * len(REGIMES)
        * len(TASKS)
        * len(MODELS)
        * len(CONDITIONS)
        * OUTER_SPLITS[analysis]
        for analysis in ANALYSES
    )
)

if EXPECTED_ROW_ARITHMETIC != EXPECTED_ROWS:
    raise AssertionError("integrated-only row arithmetic is inconsistent")


def representation_candidates(family: str) -> tuple[dict, ...]:
    """Return the frozen representation grid for one family."""

    if family in STATIC_FAMILIES:
        return ({},)
    if family in COMPOSITE_FAMILIES:
        return tuple(dict(x) for x in INTEGRATED_REPRESENTATION_CANDIDATES)
    if family not in LEARNED_FAMILIES:
        raise KeyError(family)
    return tuple(dict(x) for x in REPRESENTATION_CANDIDATES[family])


def validate_requested_matrix(
    *,
    families,
    regimes,
    analyses,
    tasks,
    models,
    conditions,
) -> None:
    """Reject accidental condition-B, extra-family, or partial production runs."""

    requested = {
        "families": tuple(families),
        "regimes": tuple(regimes),
        "analyses": tuple(analyses),
        "tasks": tuple(tasks),
        "models": tuple(models),
        "conditions": tuple(conditions),
    }
    expected = {
        "families": FAMILIES,
        "regimes": REGIMES,
        "analyses": ANALYSES,
        "tasks": TASKS,
        "models": MODELS,
        "conditions": CONDITIONS,
    }
    for key, allowed in expected.items():
        if not requested[key] or not set(requested[key]) <= set(allowed):
            raise ValueError(f"unsupported {key}: {requested[key]}")


def full_matrix_row_count(
    *,
    families=FAMILIES,
    regimes=REGIMES,
    analyses=ANALYSES,
    tasks=TASKS,
    models=MODELS,
    conditions=CONDITIONS,
) -> int:
    """Compute the expected outer-row count for a requested matrix."""

    return sum(
        len(families)
        * len(regimes)
        * len(tasks)
        * len(models)
        * len(conditions)
        * OUTER_SPLITS[analysis]
        for analysis in analyses
    )
