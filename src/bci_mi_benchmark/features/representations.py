from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from bci_mi_benchmark.features.sensorimotor_bp import transform as sensorimotor_transform
from bci_mi_benchmark.features.csp import CSPFeatures
from bci_mi_benchmark.features.fbcsp import FBCSPFeatures

ACTIVE_FAMILIES = ("sensorimotor_bp", "csp", "fbcsp")
INTEGRATED_FAMILY = "integrated_3"
RUNNER_FAMILIES = ACTIVE_FAMILIES + (INTEGRATED_FAMILY,)
LEARNED_FAMILIES = ("csp", "fbcsp", INTEGRATED_FAMILY)
REPRESENTATION_CANDIDATES = {
    "sensorimotor_bp": ({},),
    "csp": ({"n_components": 4}, {"n_components": 6}, {"n_components": 8}),
    "fbcsp": ({"n_components": 4}, {"n_components": 6}, {"n_components": 8}),
    INTEGRATED_FAMILY: tuple(
        {"csp_n_components": csp_n, "fbcsp_n_components": fbcsp_n}
        for csp_n in (4, 6, 8)
        for fbcsp_n in (4, 6, 8)
    ),
}


def _prefixed_names(prefix: str, names) -> list[str]:
    return [f"{prefix}::{name}" for name in names]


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
        if self.family == INTEGRATED_FAMILY:
            blocks = []
            names = []
            for prefix, fitted in self.model:
                features, feature_names = fitted.transform(X_epochs)
                blocks.append(features)
                names.extend(_prefixed_names(prefix, feature_names))
            return np.column_stack(blocks), names
        features = self.model.transform(X_epochs)
        return features, self.model.feature_names()


def fit_representation(family: str, params: dict, X_train: np.ndarray, y_train: np.ndarray, sfreq: float, channel_names):
    if family not in RUNNER_FAMILIES:
        raise KeyError(family)
    channel_names = tuple(map(str, channel_names))
    if family == "sensorimotor_bp":
        fitted = FittedRepresentation(family, dict(params), float(sfreq), channel_names, None)
        Xf, names = fitted.transform(X_train)
        return fitted, Xf, names
    if family == INTEGRATED_FAMILY:
        bp_rep, bp_features, bp_names = fit_representation(
            "sensorimotor_bp", {}, X_train, y_train, sfreq, channel_names
        )
        csp_rep, csp_features, csp_names = fit_representation(
            "csp", {"n_components": int(params["csp_n_components"])},
            X_train, y_train, sfreq, channel_names,
        )
        fbcsp_rep, fbcsp_features, fbcsp_names = fit_representation(
            "fbcsp", {"n_components": int(params["fbcsp_n_components"])},
            X_train, y_train, sfreq, channel_names,
        )
        fitted = FittedRepresentation(
            family,
            dict(params),
            float(sfreq),
            channel_names,
            (("sensorimotor_bp", bp_rep), ("csp", csp_rep), ("fbcsp", fbcsp_rep)),
        )
        Xf = np.column_stack([bp_features, csp_features, fbcsp_features])
        names = (
            _prefixed_names("sensorimotor_bp", bp_names)
            + _prefixed_names("csp", csp_names)
            + _prefixed_names("fbcsp", fbcsp_names)
        )
        return fitted, Xf, names
    if family == "csp":
        model = CSPFeatures(float(sfreq), 8.0, 30.0, int(params["n_components"])).fit(X_train, y_train)
    else:
        model = FBCSPFeatures(float(sfreq), ((8, 13), (13, 20), (20, 30)), int(params["n_components"])).fit(X_train, y_train)
    fitted = FittedRepresentation(family, dict(params), float(sfreq), channel_names, model)
    Xf = model.transform(X_train)
    names = model.feature_names()
    return fitted, Xf, names
