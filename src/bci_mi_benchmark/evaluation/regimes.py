from __future__ import annotations
import numpy as np
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold

from bci_mi_benchmark.selection.sbs import sequential_backward_select

def macro_f1(y, p):
    return float(f1_score(y, p, average="macro", zero_division=0))

def choose_params_relaxed(X, y, model, grid):
    rows = []
    for params in ParameterGrid(grid):
        m = clone(model).set_params(**params)
        m.fit(X, y)
        rows.append((macro_f1(y, m.predict(X)), dict(params)))
    best = max(x[0] for x in rows)
    # stable configured-order tie break
    return next(params for score, params in rows if np.isclose(score, best, rtol=0, atol=1e-12)), rows

def choose_params_nested(X, y, model, grid, splits):
    rows = []
    for params in ParameterGrid(grid):
        scores = []
        for tr, va in splits:
            m = clone(model).set_params(**params)
            m.fit(X[tr], y[tr])
            scores.append(macro_f1(y[va], m.predict(X[va])))
        rows.append((float(np.mean(scores)), dict(params)))
    best = max(x[0] for x in rows)
    return next(params for score, params in rows if np.isclose(score, best, rtol=0, atol=1e-12)), rows

def make_inner_within(y_train, subject, outer_fold, seed=42):
    return list(StratifiedKFold(
        n_splits=4, shuffle=True, random_state=seed + int(subject) * 100 + int(outer_fold)
    ).split(np.zeros(len(y_train)), y_train))
