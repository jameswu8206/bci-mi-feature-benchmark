from __future__ import annotations
import numpy as np


# The verified epoch cache stores EEG in volts.  MNE's covariance/GEVD path
# can lose positive-definiteness at this amplitude when a small training
# scope is also rank deficient.  Work internally in millivolts for numerical
# conditioning, then undo the resulting constant log-power offset in
# ``transform`` so feature values remain expressed in log(V^2).
_INTERNAL_AMPLITUDE_SCALE = 1e3
_LOG_POWER_SCALE_CORRECTION = 2.0 * np.log(_INTERNAL_AMPLITUDE_SCALE)

class CSPFeatures:
    def __init__(self, sfreq: float, l_freq: float = 8.0, h_freq: float = 30.0, n_components: int = 4):
        self.sfreq = float(sfreq)
        self.l_freq = float(l_freq)
        self.h_freq = float(h_freq)
        self.n_components = int(n_components)
        self._csp = None

    def _filter(self, X):
        import mne
        return mne.filter.filter_data(
            np.asarray(X, dtype=float) * _INTERNAL_AMPLITUDE_SCALE,
            self.sfreq, self.l_freq, self.h_freq,
            method="iir", iir_params={"order": 4, "ftype": "butter"}, verbose=False,
        )

    def fit(self, X, y):
        from mne.decoding import CSP
        Xf = self._filter(X)
        self._csp = CSP(
            n_components=self.n_components,
            reg=None,
            log=True,
            cov_est="concat",
            norm_trace=False,
            transform_into="average_power",
            restr_type="whitening",
            rank=None,
            component_order="mutual_info",
        )
        self._csp.fit(Xf, y)
        return self

    def transform(self, X):
        if self._csp is None:
            raise RuntimeError("CSPFeatures must be fit on training data before transform")
        return self._csp.transform(self._filter(X)) - _LOG_POWER_SCALE_CORRECTION

    def feature_names(self):
        return [f"CSP_{self.l_freq:g}_{self.h_freq:g}_c{i+1}" for i in range(self.n_components)]
