from __future__ import annotations
import numpy as np
from bci_mi_benchmark.features.csp import CSPFeatures

class FBCSPFeatures:
    def __init__(self, sfreq: float, bands=((8,13),(13,20),(20,30)), n_components: int = 4):
        self.sfreq = float(sfreq)
        self.bands = tuple(tuple(map(float, b)) for b in bands)
        self.n_components = int(n_components)
        self.models = []

    def fit(self, X, y):
        self.models = []
        for lo, hi in self.bands:
            model = CSPFeatures(self.sfreq, lo, hi, self.n_components).fit(X, y)
            self.models.append(model)
        return self

    def transform(self, X):
        if not self.models:
            raise RuntimeError("FBCSPFeatures must be fit before transform")
        return np.column_stack([m.transform(X) for m in self.models])

    def feature_names(self):
        return [name for m in self.models for name in m.feature_names()]
