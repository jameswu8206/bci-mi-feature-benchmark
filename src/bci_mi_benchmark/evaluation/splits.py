from __future__ import annotations
import json, numpy as np
from sklearn.model_selection import StratifiedKFold
from bci_mi_benchmark.constants import SEED, SUBJECTS

def outer_split_manifest(y: np.ndarray, subjects: np.ndarray, seed: int = SEED) -> dict:
    manifest = {"seed": int(seed), "inter_subject": [], "within_subject": []}
    all_idx = np.arange(len(y), dtype=int)

    for s in SUBJECTS:
        test = all_idx[subjects == s]
        train = all_idx[subjects != s]
        manifest["inter_subject"].append({
            "subject": int(s), "outer_fold": f"held_out_subject_{s}",
            "train_indices": train.tolist(), "test_indices": test.tolist(),
        })

    for s in SUBJECTS:
        person_idx = all_idx[subjects == s]
        ys = y[subjects == s]
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + int(s))
        for fold, (tr, te) in enumerate(splitter.split(np.zeros(len(ys)), ys), start=1):
            manifest["within_subject"].append({
                "subject": int(s), "outer_fold": int(fold),
                "train_indices": person_idx[tr].tolist(), "test_indices": person_idx[te].tolist(),
            })
    return manifest

def write_manifest(path, manifest):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
