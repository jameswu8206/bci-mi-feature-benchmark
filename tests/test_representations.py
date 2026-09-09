import numpy as np

from bci_mi_benchmark.features.representations import fit_representation


def test_fbcsp_fit_transform_is_compact_and_consistent():
    import mne
    mne.set_log_level("ERROR")
    rng = np.random.default_rng(23)
    X = rng.normal(size=(20, 10, 400))
    y = np.repeat([31, 32], 10)
    fitted, train_features, names = fit_representation(
        "fbcsp", {"n_components": 4}, X[:16], y[:16], 100.0,
        ("C3","C4","FC3","FC4","CP3","CP4","F3","F4","P3","P4"),
    )
    eval_features, eval_names = fitted.transform(X[16:])
    assert train_features.shape == (16, 12)
    assert eval_features.shape == (4, 12)
    assert list(names) == list(eval_names)
    assert len(names) == 12
