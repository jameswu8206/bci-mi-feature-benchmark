from __future__ import annotations

from collections import Counter
from io import BytesIO
from pathlib import Path
import argparse
import json
import zipfile
import numpy as np

from bci_mi_benchmark.constants import (
    FINAL_CHANNELS,
    CUE_DURATION_S,
    MI_DURATION_S,
    EPOCH_DURATION_S,
    N_EPOCHS_PER_CLASS,
    SUBJECTS,
    TRIGGER_REST,
    TRIGGER_LEFT,
    TRIGGER_RIGHT,
)
from bci_mi_benchmark.data.provenance import sha256_file, software_versions, write_json
from bci_mi_benchmark.preprocessing.locked import preprocess_cnt

EXPECTED_LABEL_COUNTS = {
    TRIGGER_REST: N_EPOCHS_PER_CLASS,
    TRIGGER_LEFT: N_EPOCHS_PER_CLASS,
    TRIGGER_RIGHT: N_EPOCHS_PER_CLASS,
}
LABEL_NAME = {TRIGGER_REST: "rest", TRIGGER_LEFT: "left", TRIGGER_RIGHT: "right"}


def semantic_array_sha256(array: np.ndarray) -> str:
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(array).tobytes(order="C")).hexdigest()


def _npy_bytes(array: np.ndarray) -> bytes:
    buffer = BytesIO()
    np.lib.format.write_array(buffer, np.asarray(array), allow_pickle=False)
    return buffer.getvalue()


def write_deterministic_npz(path: str | Path, arrays: dict[str, np.ndarray]) -> None:
    """Write an NPZ with stable entry ordering and fixed ZIP timestamps."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o600 << 16
            zf.writestr(info, _npy_bytes(arrays[name]), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def load_source_manifest(path: str | Path) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = manifest.get("source_cnt_files", [])
    subjects = [int(row["subject"]) for row in entries]
    if subjects != list(SUBJECTS):
        raise ValueError(f"Source manifest subjects {subjects} != expected {list(SUBJECTS)}")
    return manifest


def verify_source_files(cnt_dir: str | Path, source_manifest: dict) -> list[tuple[int, Path, str]]:
    """Verify all five source files before any preprocessing starts."""
    cnt_dir = Path(cnt_dir)
    verified = []
    for row in source_manifest["source_cnt_files"]:
        subject = int(row["subject"])
        path = cnt_dir / row["filename"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing S{subject} CNT: {path}")
        actual = sha256_file(path)
        expected = str(row["sha256"]).lower()
        if actual.lower() != expected:
            raise ValueError(f"S{subject} CNT SHA-256 mismatch: {actual} != {expected}")
        verified.append((subject, path, actual))
    if [x[0] for x in verified] != list(SUBJECTS):
        raise AssertionError("Expected exactly S1-S5")
    return verified


def _epoch_identity_rows(subject: int, labels: np.ndarray, event_samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    counters = Counter()
    epoch_ids = []
    class_ordinals = []
    for label, sample in zip(labels.tolist(), event_samples.tolist()):
        label = int(label)
        counters[label] += 1
        ordinal = counters[label]
        epoch_ids.append(f"S{subject}:{LABEL_NAME[label]}:{ordinal:02d}:sample:{int(sample)}")
        class_ordinals.append(ordinal)
    return np.asarray(epoch_ids, dtype="U64"), np.asarray(class_ordinals, dtype=np.int16)


def build_epoch_cache(
    cnt_dir: str | Path,
    source_manifest_json: str | Path,
    output_npz: str | Path,
    completed_manifest_json: str | Path,
) -> dict:
    source_manifest = load_source_manifest(source_manifest_json)
    verified_files = verify_source_files(cnt_dir, source_manifest)

    xs, ys, subjects, epoch_ids, class_ordinals, source_samples = [], [], [], [], [], []
    subject_meta = []

    for subject, path, verified_sha in verified_files:
        epochs, meta = preprocess_cnt(path, subject)
        data = epochs.get_data(copy=True)
        labels = epochs.events[:, 2].astype(np.int16)
        samples = epochs.events[:, 0].astype(np.int64)

        if float(epochs.info["sfreq"]) != 1000.0:
            raise ValueError(f"S{subject} sampling rate {epochs.info['sfreq']} != 1000 Hz; resampling is not authorized")
        if data.shape != (120, 29, 4000):
            raise ValueError(f"S{subject} epoch shape {data.shape} != (120, 29, 4000)")
        if tuple(epochs.ch_names) != FINAL_CHANNELS:
            raise ValueError(f"S{subject} channel order differs from frozen 29-channel order")
        counts = Counter(map(int, labels.tolist()))
        if dict(counts) != EXPECTED_LABEL_COUNTS:
            raise ValueError(f"S{subject} label counts {dict(counts)} != {EXPECTED_LABEL_COUNTS}")

        ids, ordinals = _epoch_identity_rows(subject, labels, samples)
        if len(set(ids.tolist())) != 120:
            raise AssertionError(f"S{subject} epoch identities are not unique")

        xs.append(data)
        ys.append(labels)
        subjects.append(np.full(120, subject, dtype=np.int16))
        epoch_ids.append(ids)
        class_ordinals.append(ordinals)
        source_samples.append(samples)
        subject_meta.append({
            **meta.__dict__,
            "source_filename": path.name,
            "source_file_sha256": verified_sha,
            "epoch_shape": list(data.shape),
            "label_counts": {LABEL_NAME[k]: int(v) for k, v in EXPECTED_LABEL_COUNTS.items()},
            "first_source_event_sample": int(samples.min()),
            "last_source_event_sample": int(samples.max()),
        })

    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys)
    s = np.concatenate(subjects)
    ids = np.concatenate(epoch_ids)
    ordinals = np.concatenate(class_ordinals)
    event_samples = np.concatenate(source_samples)

    if X.shape != (600, 29, 4000):
        raise AssertionError(f"Concatenated cache shape {X.shape} != (600, 29, 4000)")
    if len(np.unique(ids)) != 600:
        raise AssertionError("Epoch identities must be globally unique")
    for subject in SUBJECTS:
        mask = s == subject
        counts = Counter(map(int, y[mask].tolist()))
        if dict(counts) != EXPECTED_LABEL_COUNTS:
            raise AssertionError(f"S{subject} concatenated class counts changed: {dict(counts)}")

    arrays = {
        "X_epochs": X,
        "channel_names": np.asarray(FINAL_CHANNELS, dtype="U16"),
        "class_ordinal": ordinals,
        "epoch_ids": ids,
        "sfreq": np.asarray([1000.0], dtype=np.float64),
        "source_event_samples": event_samples,
        "subjects": s,
        "y": y,
    }
    write_deterministic_npz(output_npz, arrays)

    manifest = {
        "status": "COMPLETE",
        "shape": list(X.shape),
        "dtype": str(X.dtype),
        "sampling_rate_hz": 1000.0,
        "channel_order": list(FINAL_CHANNELS),
        "label_mapping": {"rest": TRIGGER_REST, "left": TRIGGER_LEFT, "right": TRIGGER_RIGHT},
        "class_counts_per_subject": {"rest": 40, "left": 40, "right": 40},
        "subjects": list(SUBJECTS),
        "epoch_duration_s": EPOCH_DURATION_S,
        "protocol": {
            "initial_rest_s": 160.0,
            "rest_segmentation": "40 x 4 s",
            "cue_duration_s": CUE_DURATION_S,
            "mi_duration_s": MI_DURATION_S,
            "cue_is_classifier_class": False,
            "left_mi_epochs": "40 x 4 s",
            "right_mi_epochs": "40 x 4 s",
        },
        "preprocessing_version": "locked-v1",
        "source_manifest_file": Path(source_manifest_json).name,
        "source_manifest_sha256": sha256_file(source_manifest_json),
        "source_files": subject_meta,
        "array_semantic_sha256": {name: semantic_array_sha256(value) for name, value in arrays.items()},
        "cache_file": Path(output_npz).name,
        "cache_file_sha256": sha256_file(output_npz),
        "epoch_identity_scheme": "S{subject}:{class}:{class_ordinal}:sample:{source_event_sample}",
        "creation_command": "python -m bci_mi_benchmark.data.epoch_cache --cnt-dir <dir> --source-manifest data_manifest/source_manifest.json --output <cache.npz> --manifest <completed_manifest.json>",
        "software_versions": software_versions(),
        "resampled": False,
    }
    write_json(completed_manifest_json, manifest)
    return manifest



def validate_completed_cache_manifest(cache_path: str | Path, manifest_path: str | Path) -> dict:
    """Validate that a completed manifest is bound to the exact cache bytes and frozen protocol."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETE":
        raise ValueError("epoch-cache manifest status must be COMPLETE")
    actual_sha = sha256_file(cache_path)
    if manifest.get("cache_file_sha256") != actual_sha:
        raise ValueError("epoch-cache manifest cache SHA-256 mismatch")
    if manifest.get("shape") != [600, 29, 4000]:
        raise ValueError("epoch-cache manifest shape mismatch")
    if float(manifest.get("sampling_rate_hz", -1)) != 1000.0:
        raise ValueError("epoch-cache manifest sampling rate mismatch")
    if tuple(manifest.get("channel_order", ())) != FINAL_CHANNELS:
        raise ValueError("epoch-cache manifest channel order mismatch")
    if manifest.get("class_counts_per_subject") != {"rest": 40, "left": 40, "right": 40}:
        raise ValueError("epoch-cache manifest class counts mismatch")
    if manifest.get("subjects") != list(SUBJECTS):
        raise ValueError("epoch-cache manifest subjects mismatch")
    if manifest.get("resampled") is not False:
        raise ValueError("epoch-cache manifest must record resampled=false")
    return manifest

def load_epoch_cache(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as npz:
        required = {"X_epochs", "y", "subjects", "epoch_ids", "channel_names", "sfreq", "source_event_samples", "class_ordinal"}
        missing = required - set(npz.files)
        if missing:
            raise ValueError(f"Epoch cache missing arrays: {sorted(missing)}")
        out = {name: npz[name] for name in required}
    if out["X_epochs"].shape != (600, 29, 4000):
        raise ValueError(f"Cache shape {out['X_epochs'].shape} != (600, 29, 4000)")
    if float(out["sfreq"][0]) != 1000.0:
        raise ValueError("Cache sampling rate must be exactly 1000 Hz")
    if tuple(map(str, out["channel_names"].tolist())) != FINAL_CHANNELS:
        raise ValueError("Cache channel order mismatch")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verified deterministic 600-epoch BCI cache from the five source CNT files.")
    parser.add_argument("--cnt-dir", required=True, type=Path)
    parser.add_argument("--source-manifest", default=Path("data_manifest/source_manifest.json"), type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    manifest = build_epoch_cache(args.cnt_dir, args.source_manifest, args.output, args.manifest)
    print(json.dumps({"status": manifest["status"], "cache_file_sha256": manifest["cache_file_sha256"], "shape": manifest["shape"]}, indent=2))


if __name__ == "__main__":
    main()
