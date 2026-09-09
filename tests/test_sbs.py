import numpy as np
from bci_mi_benchmark.selection.sbs import sequential_backward_select
from bci_mi_benchmark.validation.result_validation import validate_sbs

def test_sbs_runs_to_one_and_chooses_smallest_tied_best():
    X = np.zeros((8, 4))
    y = np.array([0,0,0,0,1,1,1,1])
    # Every subset scores 1.0, so best must be the one-feature endpoint.
    out = sequential_backward_select(X, y, lambda subset: 1.0)
    assert [h["subset_size"] for h in out["history"]] == [4,3,2,1]
    assert out["best_subset_size"] == 1
    validate_sbs(out)
