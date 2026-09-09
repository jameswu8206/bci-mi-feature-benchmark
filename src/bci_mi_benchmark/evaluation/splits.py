from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold

from bci_mi_benchmark.constants import SEED, SUBJECTS
from bci_mi_benchmark.data.epoch_cache import load_epoch_cache, validate_completed_cache_manifest
from bci_mi_benchmark.data.provenance import sha256_file


def outer_split_manifest(y: np.ndarray, subjects: np.ndarray, seed: int = SEED, cache_sha256: str | None = None) -> dict:
    """Create the frozen outer split manifest shared by strict and relaxed regimes.

    Authoritative V3 within-subject outer split seed is exactly 42 for each participant.
    Participant identity does not perturb the outer seed. Inner seeds are handled separately.
    """
    manifest = {
        "schema_version": 2,
        "outer_seed": int(seed),
        "within_outer_seed_rule": "StratifiedKFold(5, shuffle=True, random_state=42) independently per participant",
        "inter_subject": [],
        "within_subject": [],
    }
    if cache_sha256 is not None:
        manifest["cache_file_sha256"] = str(cache_sha256)
    all_idx = np.arange(len(y), dtype=int)

    for subject in SUBJECTS:
        test = all_idx[subjects == subject]
        train = all_idx[subjects != subject]
        manifest["inter_subject"].append({
            "subject": int(subject),
            "outer_fold": f"held_out_subject_{subject}",
            "train_indices": train.tolist(),
            "test_indices": test.tolist(),
        })

    for subject in SUBJECTS:
        person_idx = all_idx[subjects == subject]
        ys = y[person_idx]
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(seed))
        for fold, (tr, te) in enumerate(splitter.split(np.zeros(len(ys)), ys), start=1):
            manifest["within_subject"].append({
                "subject": int(subject),
                "outer_fold": int(fold),
                "train_indices": person_idx[tr].tolist(),
                "test_indices": person_idx[te].tolist(),
            })
    return manifest


def write_manifest(path: str | Path, manifest: dict) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return sha256_file(path)


def make_inner_within(y_train: np.ndarray, subject: int, outer_fold: int, seed: int = SEED):
    splitter = StratifiedKFold(
        n_splits=4,
        shuffle=True,
        random_state=int(seed) + int(subject) * 100 + int(outer_fold),
    )
    return [(tr, va, {"inner_fold": i}) for i, (tr, va) in enumerate(
        splitter.split(np.zeros(len(y_train)), y_train), start=1
    )]


def make_inner_inter(subjects_train: np.ndarray):
    """Subject-wise inner CV over the four participants in an outer LOPO training set."""
    subjects_train = np.asarray(subjects_train, dtype=int)
    unique = sorted(map(int, np.unique(subjects_train).tolist()))
    if len(unique) != 4:
        raise ValueError(f"Inter-subject inner CV requires exactly four outer-training subjects, got {unique}")
    rows = []
    for inner_fold, held_out in enumerate(unique, start=1):
        va = np.flatnonzero(subjects_train == held_out)
        tr = np.flatnonzero(subjects_train != held_out)
        if len(tr) == 0 or len(va) == 0:
            raise AssertionError("Empty inter-subject inner split")
        rows.append((tr, va, {"inner_fold": inner_fold, "held_out_subject": held_out}))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the authoritative deterministic outer split manifest.")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache-manifest", required=True, type=Path)
    parser.add_argument("--expected-cache-sha256")
    args = parser.parse_args()
    actual_cache_sha = sha256_file(args.cache)
    if args.expected_cache_sha256 and actual_cache_sha != args.expected_cache_sha256.lower():
        raise SystemExit(f"cache SHA mismatch: {actual_cache_sha} != {args.expected_cache_sha256}")
    validate_completed_cache_manifest(args.cache, args.cache_manifest)
    cache = load_epoch_cache(args.cache)
    manifest = outer_split_manifest(cache["y"], cache["subjects"], seed=SEED, cache_sha256=actual_cache_sha)
    split_sha = write_manifest(args.output, manifest)
    print(json.dumps({"status": "PASS", "split_manifest_sha256": split_sha, "cache_file_sha256": actual_cache_sha}, indent=2))


if __name__ == "__main__":
    main()
