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


def test_integrated_three_family_fit_transform_is_compact_and_consistent():
    import mne

    mne.set_log_level("ERROR")
    rng = np.random.default_rng(29)
    X = rng.normal(size=(24, 10, 400))
    y = np.repeat([31, 32], 12)
    fitted, train_features, names = fit_representation(
        "integrated_3",
        {"csp_n_components": 4, "fbcsp_n_components": 4},
        X[:20],
        y[:20],
        100.0,
        ("C3", "C4", "FC3", "FC4", "CP3", "CP4", "F3", "F4", "P3", "P4"),
    )
    eval_features, eval_names = fitted.transform(X[20:])
    assert train_features.shape == (20, 37)  # 21 BP + 4 CSP + 3*4 FBCSP
    assert eval_features.shape == (4, 37)
    assert list(names) == list(eval_names)
    assert names[0].startswith("sensorimotor_bp::")
    assert any(name.startswith("csp::") for name in names)
    assert any(name.startswith("fbcsp::") for name in names)
    assert np.isfinite(train_features).all()
    assert np.isfinite(eval_features).all()


def test_csp_and_fbcsp_whitening_handles_rank_deficient_epochs():
    """The numerical repair must be fixed and finite on reduced-rank EEG."""
    import mne

    mne.set_log_level("ERROR")
    rng = np.random.default_rng(71)
    # Keep the scale of the real cache (volts) and exercise a rank-deficient
    # channel covariance in a small training scope.
    X = 1e-5 * rng.normal(size=(24, 12, 400))
    # Rereferencing/interpolation can create dependent directions in real data.
    X[:, 11, :] = X[:, 0, :]
    X[:, 10, :] = 0.5 * X[:, 1, :] + 1e-10 * rng.normal(size=(24, 400))
    y = np.repeat([31, 32], 12)
    channel_names = tuple(f"EEG{i}" for i in range(12))

    for family in ("csp", "fbcsp"):
        for n_components in (4, 6, 8):
            fitted, train_features, names = fit_representation(
                family,
                {"n_components": n_components},
                X[:20],
                y[:20],
                100.0,
                channel_names,
            )
            eval_features, eval_names = fitted.transform(X[20:])
            assert train_features.shape[1] == len(names)
            assert eval_features.shape == (4, len(names))
            assert list(names) == list(eval_names)
            assert np.isfinite(train_features).all()
            assert np.isfinite(eval_features).all()

            models = [fitted.model._csp] if family == "csp" else [m._csp for m in fitted.model.models]
            assert all(model.reg is None for model in models)
            assert all(model.restr_type == "whitening" for model in models)
