import numpy as np

from bci_mi_benchmark.evaluation.runner import run_outer_row
from bci_mi_benchmark.validation.result_validation import validate_prediction_row, validate_row_boundaries


def _synthetic_cache():
    rng = np.random.default_rng(7)
    subjects = np.repeat(np.arange(1, 6), 16)
    y = np.tile(np.repeat([31, 32], 8), 5)
    channels = np.asarray(["C3","C4","FC3","FC4","CP3","CP4"])
    X = rng.normal(size=(80, 6, 400))
    t = np.arange(400) / 100.0
    X[y == 32, 1, :] += 0.4 * np.sin(2 * np.pi * 10 * t)
    return {
        "X_epochs": X,
        "y": y,
        "subjects": subjects,
        "channel_names": channels,
        "sfreq": np.asarray([100.0]),
    }


def test_strict_inter_subject_static_runner_keeps_outer_test_out_of_selection():
    cache = _synthetic_cache()
    test = np.flatnonzero(cache["subjects"] == 1)
    train = np.flatnonzero(cache["subjects"] != 1)
    split = {
        "subject": 1,
        "outer_fold": "held_out_subject_1",
        "train_indices": train.tolist(),
        "test_indices": test.tolist(),
    }
    row = run_outer_row(
        cache=cache,
        split_row=split,
        split_manifest_sha256="split",
        cache_file_sha256="cache",
        family="sensorimotor_bp",
        regime="strict_nested",
        analysis="inter_subject",
        task="left_right",
        model_name="LDA",
        condition="A",
    )
    assert len(row["inner_splits"]) == 4
    assert [x["held_out_subject"] for x in row["inner_splits"]] == [2,3,4,5]
    assert row["split_id"] == "inter_subject:S1:held_out_subject_1"
    assert row["git_commit"] == "UNSPECIFIED"
    validate_prediction_row(row)
    validate_row_boundaries(row)


def test_strict_csp_runner_fits_only_inner_train_and_outer_train(monkeypatch):
    import mne
    import bci_mi_benchmark.evaluation.runner as runner

    mne.set_log_level("ERROR")
    rng = np.random.default_rng(19)
    subjects = np.repeat(np.arange(1, 6), 16)
    y = np.tile(np.repeat([31, 32], 8), 5)
    channels = np.asarray(["C3","C4","FC3","FC4","CP3","CP4","F3","F4","P3","P4"])
    X = rng.normal(size=(80, 10, 400))
    t = np.arange(400) / 100.0
    X[y == 32, 1, :] += 0.7 * np.sin(2 * np.pi * 10 * t)
    cache = {"X_epochs": X, "y": y, "subjects": subjects, "channel_names": channels, "sfreq": np.asarray([100.0])}
    test = np.flatnonzero(subjects == 1)
    train = np.flatnonzero(subjects != 1)
    split = {"subject": 1, "outer_fold": "held_out_subject_1", "train_indices": train.tolist(), "test_indices": test.tolist()}

    monkeypatch.setitem(runner.REPRESENTATION_CANDIDATES, "csp", ({"n_components": 4},))
    row = runner.run_outer_row(
        cache=cache,
        split_row=split,
        split_manifest_sha256="split",
        cache_file_sha256="cache",
        family="csp",
        regime="strict_nested",
        analysis="inter_subject",
        task="left_right",
        model_name="LDA",
        condition="A",
    )

    records = row["fit_scope_records"]
    inner = [r for r in records if r["phase"] == "inner_selection"]
    outer = [r for r in records if r["phase"] == "outer_refit"]
    assert len(inner) == 4
    assert all(r["fit_count"] == 1 for r in inner)
    assert len(outer) == 1
    assert set(outer[0]["fit_indices"]) == set(train.tolist())
    assert all(not (set(r["fit_indices"]) & set(test.tolist())) for r in records)
    validate_prediction_row(row)
    validate_row_boundaries(row)
