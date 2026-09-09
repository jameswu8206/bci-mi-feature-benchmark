from __future__ import annotations
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

def validate_sbs(result):
    hist = result["history"]
    sizes = [int(x["subset_size"]) for x in hist]
    if sizes != list(range(sizes[0], 0, -1)):
        raise AssertionError("SBS trajectory must include every subset size down to 1")
    max_score = max(float(x["score"]) for x in hist)
    tied = [x for x in hist if np.isclose(float(x["score"]), max_score, rtol=0, atol=1e-12)]
    smallest = min(int(x["subset_size"]) for x in tied)
    if int(result["best_subset_size"]) != smallest:
        raise AssertionError("smallest-subset trajectory tie rule violated")

def validate_prediction_row(row):
    yt = np.asarray(row["y_true"])
    yp = np.asarray(row["y_pred"])
    if len(yt) != len(yp):
        raise AssertionError("prediction length mismatch")
    if not np.isclose(accuracy_score(yt, yp), row["accuracy"]):
        raise AssertionError("accuracy mismatch")
    if not np.isclose(f1_score(yt, yp, average="macro", zero_division=0), row["macro_f1"]):
        raise AssertionError("macro-F1 mismatch")
