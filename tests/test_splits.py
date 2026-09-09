import numpy as np
from bci_mi_benchmark.evaluation.splits import outer_split_manifest

def test_outer_split_counts_and_disjointness():
    y = np.tile(np.repeat([18,31,32], 40), 5)
    subjects = np.repeat(np.arange(1,6), 120)
    m = outer_split_manifest(y, subjects)
    assert len(m["inter_subject"]) == 5
    assert len(m["within_subject"]) == 25
    for row in m["inter_subject"] + m["within_subject"]:
        assert not (set(row["train_indices"]) & set(row["test_indices"]))
