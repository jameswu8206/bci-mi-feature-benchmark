import pytest
from bci_mi_benchmark.validation.result_validation import (
    REGIMES, ANALYSES, TASKS, MODELS, CONDITIONS,
    validate_matrix_coverage, validate_participant_aggregation,
)
from bci_mi_benchmark.features.representations import ACTIVE_FAMILIES


def _full_matrix_stub_rows():
    rows = []
    for family in ACTIVE_FAMILIES:
        for regime in REGIMES:
            for analysis in ANALYSES:
                if analysis == "inter_subject":
                    outer = [(s, f"held_out_subject_{s}") for s in range(1, 6)]
                else:
                    outer = [(s, fold) for s in range(1, 6) for fold in range(1, 6)]
                for task in TASKS:
                    for model in MODELS:
                        for condition in CONDITIONS:
                            for subject, fold in outer:
                                rows.append({
                                    "feature_family": family,
                                    "regime": regime,
                                    "analysis": analysis,
                                    "task": task,
                                    "model": model,
                                    "condition": condition,
                                    "subject": subject,
                                    "outer_fold": fold,
                                })
    return rows


def test_full_matrix_row_invariant_and_validator():
    rows = _full_matrix_stub_rows()
    assert len(rows) == 4320
    validate_matrix_coverage(rows)
    validate_participant_aggregation(rows)


def test_full_matrix_validator_rejects_missing_outer_row():
    rows = _full_matrix_stub_rows()
    rows.pop()
    with pytest.raises(AssertionError, match="row count"):
        validate_matrix_coverage(rows)
