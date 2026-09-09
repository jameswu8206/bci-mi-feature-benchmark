from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from bci_mi_benchmark.features.sensorimotor_bp import transform as sensorimotor_transform
from bci_mi_benchmark.features.csp import CSPFeatures
from bci_mi_benchmark.features.fbcsp import FBCSPFeatures

ACTIVE_FAMILIES = ("sensorimotor_bp", "csp", "fbcsp")
REPRESENTATION_CANDIDATES = {
    "sensorimotor_bp": ({},),
    "csp": ({"n_components": 4}, {"n_components": 6}, {"n_components": 8}),
    "fbcsp": ({"n_components": 4}, {"n_components": 6}, {"n_components": 8}),
}


@dataclass
class FittedRepresentation:
    family: str
    params: dict
    sfreq: float
    channel_names: tuple[str, ...]
    model: object | None = None

    def transform(self, X_epochs: np.ndarray):
        if self.family == "sensorimotor_bp":
            return sensorimotor_transform(X_epochs, self.sfreq, self.channel_names)
        features = self.model.transform(X_epochs)
        return features, self.model.feature_names()


def fit_representation(family: str, params: dict, X_train: np.ndarray, y_train: np.ndarray, sfreq: float, channel_names):
    if family not in ACTIVE_FAMILIES:
        raise KeyError(family)
    channel_names = tuple(map(str, channel_names))
    if family == "sensorimotor_bp":
        fitted = FittedRepresentation(family, dict(params), float(sfreq), channel_names, None)
        Xf, names = fitted.transform(X_train)
        return fitted, Xf, names
    if family == "csp":
        model = CSPFeatures(float(sfreq), 8.0, 30.0, int(params["n_components"])).fit(X_train, y_train)
    else:
        model = FBCSPFeatures(float(sfreq), ((8, 13), (13, 20), (20, 30)), int(params["n_components"])).fit(X_train, y_train)
    fitted = FittedRepresentation(family, dict(params), float(sfreq), channel_names, model)
    Xf = model.transform(X_train)
    names = model.feature_names()
    return fitted, Xf, names
