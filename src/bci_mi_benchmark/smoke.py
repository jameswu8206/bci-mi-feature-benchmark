from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from bci_mi_benchmark.features.sensorimotor_bp import transform
from bci_mi_benchmark.models.classifiers import model_and_grid
from bci_mi_benchmark.validation.leakage_checks import assert_disjoint

def run_smoke(output_path: str | Path | None = None) -> dict:
    rng = np.random.default_rng(42)
    sfreq = 100.0
    channels = ["C3","C4","FC3","FC4","CP3","CP4"]
    n_per_class = 20
    samples = 400

    # Synthetic only: validates wiring, not scientific performance.
    X = rng.normal(size=(2 * n_per_class, len(channels), samples))
    y = np.repeat([0, 1], n_per_class)

    # Add a small class-dependent 10 Hz sensorimotor signal to C4.
    t = np.arange(samples) / sfreq
    X[y == 1, 1, :] += 0.7 * np.sin(2 * np.pi * 10.0 * t)

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=43)
    train_idx, test_idx = next(splitter.split(X, y))
    assert_disjoint(train_idx, test_idx)

    X_train_feat, names = transform(X[train_idx], sfreq, channels)
    X_test_feat, names_test = transform(X[test_idx], sfreq, channels)
    if names != names_test:
        raise AssertionError("feature name mismatch")

    model, _ = model_and_grid("LDA")
    fitted = clone(model).fit(X_train_feat, y[train_idx])
    pred = fitted.predict(X_test_feat)
    result = {
        "status": "PASS",
        "scientific_result": False,
        "purpose": "pipeline wiring micro-smoke only",
        "feature_family": "sensorimotor_bp",
        "model": "LDA",
        "condition": "A",
        "task": "synthetic_left_right",
        "train_indices": train_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "feature_count": len(names),
        "feature_names": names,
        "accuracy": float(accuracy_score(y[test_idx], pred)),
        "macro_f1": float(f1_score(y[test_idx], pred, average="macro", zero_division=0)),
        "y_true": y[test_idx].tolist(),
        "y_pred": pred.tolist(),
    }
    if output_path is not None:
        Path(output_path).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/comparison/micro_smoke.json"))
    args = parser.parse_args()
    result = run_smoke(args.output)
    print(json.dumps(result, indent=2))
