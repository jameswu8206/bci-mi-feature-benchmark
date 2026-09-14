import json

import numpy as np
import pytest

from bci_mi_benchmark.benchmarks.seven_family_ac_v1.checkpoint import (
    ExclusiveRunLock,
    sequential_backward_select_checkpointed,
)
from bci_mi_benchmark.benchmarks.seven_family_ac_v1.config import (
    COMPONENT_FAMILIES,
    EXPECTED_CELLS,
    EXPECTED_RESULT_CELLS,
    EXPECTED_ROWS,
    FAMILIES,
    full_matrix_row_count,
)
from bci_mi_benchmark.benchmarks.seven_family_ac_v1.handoff import make_a_to_c_handoff
from bci_mi_benchmark.benchmarks.seven_family_ac_v1.static_cache import (
    coherence_mask_definition,
    restricted_coherence_columns,
)
from bci_mi_benchmark.benchmarks.seven_family_ac_v1.validation import validate_sbs


def test_production_contract_is_integrated_only():
    assert FAMILIES == ("integrated_7",)
    assert len(COMPONENT_FAMILIES) == 7
    assert EXPECTED_CELLS == 48
    assert EXPECTED_RESULT_CELLS == 96
    assert EXPECTED_ROWS == 1440
    assert full_matrix_row_count() == EXPECTED_ROWS


def test_checkpointed_sbs_resumes_after_completed_step(tmp_path):
    checkpoint = tmp_path / "sbs_checkpoint.json"
    calls = {"count": 0}

    def score(subset):
        calls["count"] += 1
        if calls["count"] == 6:
            raise RuntimeError("simulated interruption after one completed SBS step")
        return 1.0

    metadata = {"job": "test", "feature_count": 4}
    with pytest.raises(RuntimeError, match="simulated interruption"):
        sequential_backward_select_checkpointed(
            4, score, checkpoint_path=checkpoint, metadata=metadata
        )

    interrupted = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert interrupted["completed"] is False
    assert [step["subset_size"] for step in interrupted["history"]] == [4, 3]
    assert interrupted["completed_subset_size"] == 3

    resumed_calls = {"count": 0}

    def resume_score(subset):
        resumed_calls["count"] += 1
        return 1.0

    result = sequential_backward_select_checkpointed(
        4, resume_score, checkpoint_path=checkpoint, metadata=metadata
    )
    validate_sbs(result)
    assert [step["subset_size"] for step in result["history"]] == [4, 3, 2, 1]
    assert result["best_subset_size"] == 1
    assert resumed_calls["count"] > 0

    calls_before_completed_resume = resumed_calls["count"]
    completed_resume = sequential_backward_select_checkpointed(
        4,
        lambda subset: (_ for _ in ()).throw(AssertionError("completed SBS rescored")),
        checkpoint_path=checkpoint,
        metadata=metadata,
    )
    assert completed_resume == result
    assert resumed_calls["count"] == calls_before_completed_resume


def test_run_lock_is_atomic_and_released(tmp_path):
    lock_path = tmp_path / "run.lock"
    metadata = {"run_id": "test", "pid": 1}
    with ExclusiveRunLock(lock_path, metadata):
        assert lock_path.exists()
        with pytest.raises(RuntimeError, match="lock exists"):
            with ExclusiveRunLock(lock_path, metadata):
                pass
    assert not lock_path.exists()


def test_a_to_c_handoff_is_explicit_and_paired():
    handoff = make_a_to_c_handoff(
        family="integrated_7",
        regime="strict_nested",
        analysis="inter_subject",
        task="left_right",
        model="LDA",
        subject=1,
        outer_fold="held_out_subject_1",
        representation_params={"csp_n_components": 4, "fbcsp_n_components": 4},
        model_params={},
        feature_names=["a", "b"],
        feature_matrix_key="integrated:test",
        selection_score=0.5,
        selection_score_source="inner_macro_f1",
        outer_train_indices=np.array([1, 2]),
        outer_test_indices=np.array([3]),
    )
    assert handoff["c_inheritance_contract"]["model_params"] == "inherit_exactly"
    assert handoff["c_inheritance_contract"]["feature_space"] == "inherit_exactly"
    assert handoff["a_original_feature_count"] == 2
    assert len(handoff["handoff_id"]) == 64


def test_project_coherence_mask_is_frozen_19_pairs_by_four_bands():
    definition = coherence_mask_definition()
    assert len(definition["channels"]) == 13
    assert definition["pair_count"] == 19
    assert definition["band_count"] == 4
    assert len(definition["feature_names"]) == 76
    indices, names = restricted_coherence_columns(definition["feature_names"])
    assert len(indices) == len(names) == 76
    assert names[0] == "COH_F3_FC3_theta"
    assert names[-1] == "COH_FC4_CP4_beta_high"
