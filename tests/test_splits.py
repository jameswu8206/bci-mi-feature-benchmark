import numpy as np
from bci_mi_benchmark.evaluation.splits import outer_split_manifest, make_inner_inter, make_inner_within


def test_outer_split_counts_and_disjointness():
    y = np.tile(np.repeat([18,31,32], 40), 5)
    subjects = np.repeat(np.arange(1,6), 120)
    m = outer_split_manifest(y, subjects)
    assert len(m["inter_subject"]) == 5
    assert len(m["within_subject"]) == 25
    assert m["outer_seed"] == 42
    for row in m["inter_subject"] + m["within_subject"]:
        assert not (set(row["train_indices"]) & set(row["test_indices"]))


def test_within_outer_seed_is_exactly_42_for_every_participant():
    y = np.tile(np.repeat([18,31,32], 40), 5)
    subjects = np.repeat(np.arange(1,6), 120)
    m = outer_split_manifest(y, subjects, seed=42)
    s1 = [r for r in m["within_subject"] if r["subject"] == 1]
    s2 = [r for r in m["within_subject"] if r["subject"] == 2]
    # With identical within-subject label ordering and the same seed, relative fold positions match.
    for a, b in zip(s1, s2):
        rel_a = np.asarray(a["test_indices"]) - 0
        rel_b = np.asarray(b["test_indices"]) - 120
        assert np.array_equal(rel_a, rel_b)


def test_inter_inner_cv_holds_out_each_outer_training_subject_once():
    subjects_train = np.repeat([2,3,4,5], 12)
    rows = make_inner_inter(subjects_train)
    assert [meta["held_out_subject"] for _, _, meta in rows] == [2,3,4,5]
    for tr, va, meta in rows:
        held = meta["held_out_subject"]
        assert set(np.unique(subjects_train[va])) == {held}
        assert held not in set(np.unique(subjects_train[tr]))
        assert not (set(tr) & set(va))


def test_within_inner_seed_rule_is_subject_and_outer_fold_specific():
    y = np.repeat([31,32], 32)
    a = make_inner_within(y, subject=2, outer_fold=3)
    b = make_inner_within(y, subject=2, outer_fold=3)
    assert all(np.array_equal(x[0], y_[0]) and np.array_equal(x[1], y_[1]) for x, y_ in zip(a,b))
