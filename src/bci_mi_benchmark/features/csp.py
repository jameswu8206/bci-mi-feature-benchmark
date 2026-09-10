from __future__ import annotations
import numpy as np


def _effective_covariance_rank(X: np.ndarray) -> int:
    """Estimate the numerical rank of a training-only covariance matrix."""
    channels = np.asarray(X, dtype=float).transpose(1, 0, 2).reshape(X.shape[1], -1)
    channels = channels - channels.mean(axis=1, keepdims=True)
    covariance = channels @ channels.T / max(channels.shape[1] - 1, 1)
    covariance = (covariance + covariance.T) / 2.0
    singular_values = np.linalg.eigvalsh(covariance)
    tolerance = (
        max(covariance.shape)
        * np.finfo(covariance.dtype).eps
        * max(float(np.max(np.abs(singular_values))), 1.0e-300)
    )
    rank = int(np.count_nonzero(singular_values > tolerance))
    if rank < 1:
        raise ValueError("training covariance has no numerically positive directions")
    return rank

class CSPFeatures:
    def __init__(self, sfreq: float, l_freq: float = 8.0, h_freq: float = 30.0, n_components: int = 4):
        self.sfreq = float(sfreq)
        self.l_freq = float(l_freq)
        self.h_freq = float(h_freq)
        self.n_components = int(n_components)
        self._csp = None
        self._fit_input = None
        self._fit_features = None

    def _filter(self, X):
        import mne
        return mne.filter.filter_data(
            np.asarray(X, dtype=float), self.sfreq, self.l_freq, self.h_freq,
            method="iir", iir_params={"order": 4, "ftype": "butter"}, verbose=False,
        )

    def fit(self, X, y):
        from mne.decoding import CSP
        Xf = self._filter(X)
        effective_rank = _effective_covariance_rank(Xf)
        self._csp = CSP(
            n_components=self.n_components,
            reg=None,
            log=True,
            cov_est="concat",
            norm_trace=False,
            transform_into="average_power",
            restr_type="whitening",
            rank={"eeg": effective_rank},
            component_order="mutual_info",
        )
        self._csp.fit(Xf, y)
        # ``fit_representation`` immediately needs features for these same
        # training epochs.  Keep the already-filtered transform so that
        # nested selection does not filter the identical array a second time.
        self._fit_input = X
        self._fit_features = self._csp.transform(Xf)
        return self

    def transform(self, X):
        if self._csp is None:
            raise RuntimeError("CSPFeatures must be fit on training data before transform")
        if X is self._fit_input:
            return self._fit_features.copy()
        return self._csp.transform(self._filter(X))

    def feature_names(self):
        return [f"CSP_{self.l_freq:g}_{self.h_freq:g}_c{i+1}" for i in range(self.n_components)]
