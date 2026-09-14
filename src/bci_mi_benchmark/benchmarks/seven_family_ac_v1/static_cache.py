"""Validation and preparation of deterministic feature caches."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from bci_mi_benchmark.data.epoch_cache import load_epoch_cache, validate_completed_cache_manifest
from bci_mi_benchmark.data.provenance import sha256_file, write_json
from bci_mi_benchmark.data.epoch_cache import write_deterministic_npz

from .config import COHERENCE_BANDS, COHERENCE_CHANNELS, COHERENCE_PAIRS
from .legacy_features import LEGACY_FORMULA_VERSION, extract_all_legacy

LEGACY_FEATURE_COUNT = 2668
LEGACY_FEATURE_MATRIX_SHA256 = "f4ebb4bf697c848e83cb4d3d6a650025e04ac4444ba1126f19fb8ea90c0e9b1f"
LEGACY_SOURCE_AUDIT_COMMIT = "6c2f7173b66b39434cdfc12face15fc4db911aa7"


def semantic_array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes(order="C")).hexdigest()


def feature_name_order_sha256(names) -> str:
    payload = ("\n".join(map(str, names)) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def restricted_coherence_columns(
    feature_names,
    *,
    channels: tuple[str, ...] = COHERENCE_CHANNELS,
    bands=COHERENCE_BANDS,
    pairs=None,
) -> tuple[np.ndarray, list[str]]:
    """Return the exact cached columns for the frozen project mask.

    The audited static cache contains all 29-channel pairwise coherence
    features in a fixed channel-pair/band order. This selector derives the
    requested fixed pair/band block by feature name and rejects any missing or
    duplicated column instead of interpolating or recomputing it.
    """

    channels = tuple(channels)
    if pairs is None:
        pairs = COHERENCE_PAIRS if channels == COHERENCE_CHANNELS else tuple(
            (left, right)
            for left_index, left in enumerate(channels)
            for right in channels[left_index + 1 :]
        )
    pairs = tuple((str(left), str(right)) for left, right in pairs)
    channel_set = set(channels)
    seen_pairs = set()
    for left, right in pairs:
        if left == right or left not in channel_set or right not in channel_set:
            raise ValueError(f"invalid coherence pair for the selected channels: {(left, right)}")
        canonical = tuple(sorted((left, right)))
        if canonical in seen_pairs:
            raise ValueError(f"duplicate coherence pair: {(left, right)}")
        seen_pairs.add(canonical)

    names = [str(name) for name in np.asarray(feature_names).tolist()]
    name_to_index = {}
    for index, name in enumerate(names):
        if name in name_to_index:
            raise ValueError(f"duplicate static feature name: {name}")
        name_to_index[name] = index
    expected = [
        f"COH_{left}_{right}_{band_name}"
        for left, right in pairs
        for band_name, _low, _high in bands
    ]
    missing = [name for name in expected if name not in name_to_index]
    if missing:
        raise ValueError(
            "verified static cache does not contain the requested coherence mask; "
            f"missing {missing[:5]}"
        )
    indices = np.asarray([name_to_index[name] for name in expected], dtype=int)
    return indices, expected


def coherence_mask_definition(
    *,
    channels: tuple[str, ...] = COHERENCE_CHANNELS,
    bands=COHERENCE_BANDS,
    pairs=None,
) -> dict:
    """Describe and hash the fixed coherence mask used by this benchmark."""

    channels = tuple(channels)
    if pairs is None:
        pairs = COHERENCE_PAIRS if channels == COHERENCE_CHANNELS else tuple(
            (left, right)
            for left_index, left in enumerate(channels)
            for right in channels[left_index + 1 :]
        )
    pairs = tuple((str(left), str(right)) for left, right in pairs)
    _indices, names = restricted_coherence_columns(
        np.asarray(names_for_mask(channels=channels, bands=bands, pairs=pairs), dtype="U64"),
        channels=channels,
        bands=bands,
        pairs=pairs,
    )
    payload = {
        "channels": list(channels),
        "pairs": [[left, right] for left, right in pairs],
        "bands": [
            {"name": name, "low": float(low), "high": float(high)}
            for name, low, high in bands
        ],
        "feature_names": names,
        "pair_count": len(pairs),
        "band_count": len(bands),
        "feature_count": len(names),
    }
    payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["mask_sha256"] = hashlib.sha256(payload_json).hexdigest()
    payload["feature_name_order_sha256"] = feature_name_order_sha256(names)
    return payload


def names_for_mask(
    *,
    channels: tuple[str, ...] = COHERENCE_CHANNELS,
    bands=COHERENCE_BANDS,
    pairs=None,
) -> list[str]:
    """Build expected coherence names for hashing without accessing data."""

    channels = tuple(channels)
    if pairs is None:
        pairs = COHERENCE_PAIRS if channels == COHERENCE_CHANNELS else tuple(
            (left, right)
            for left_index, left in enumerate(channels)
            for right in channels[left_index + 1 :]
        )
    return [
        f"COH_{left}_{right}_{band_name}"
        for left, right in pairs
        for band_name, _low, _high in bands
    ]


def _source_hash_map(manifest: dict) -> dict[int, str]:
    return {
        int(row["subject"]): str(row["source_file_sha256"]).lower()
        for row in manifest.get("source_files", [])
    }


def _audit_source_hash_map(audit: dict) -> dict[int, str]:
    rows = audit.get("source_cnt_files", [])
    return {int(row["subject"]): str(row["sha256"]).lower() for row in rows}


def _read_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def validate_legacy_arrays(
    arrays: dict[str, np.ndarray],
    epoch_cache: dict[str, np.ndarray],
    *,
    expected_matrix_sha: str | None = None,
) -> dict:
    """Validate dimensions, ordering, metadata, and finite values."""

    required = {"X", "y", "subjects", "feature_names", "channel_names", "sfreqs"}
    missing = required - set(arrays)
    if missing:
        raise ValueError(f"legacy cache missing arrays: {sorted(missing)}")
    X = np.asarray(arrays["X"])
    y = np.asarray(arrays["y"])
    subjects = np.asarray(arrays["subjects"])
    names = np.asarray(arrays["feature_names"]).astype(str)
    channels = np.asarray(arrays["channel_names"]).astype(str)
    sfreqs = np.asarray(arrays["sfreqs"], dtype=float)
    if X.shape != (600, LEGACY_FEATURE_COUNT):
        raise ValueError(f"legacy feature shape {X.shape} != (600, 2668)")
    if y.shape != (600,) or subjects.shape != (600,):
        raise ValueError("legacy labels/subjects must have 600 rows")
    if len(names) != LEGACY_FEATURE_COUNT or len(set(names.tolist())) != LEGACY_FEATURE_COUNT:
        raise ValueError("legacy feature names are missing or duplicated")
    if not np.array_equal(y, epoch_cache["y"]):
        raise ValueError("legacy cache label order differs from epoch cache")
    if not np.array_equal(subjects, epoch_cache["subjects"]):
        raise ValueError("legacy cache subject order differs from epoch cache")
    if not np.array_equal(channels, epoch_cache["channel_names"].astype(str)):
        raise ValueError("legacy cache channel order differs from epoch cache")
    if len(sfreqs) != 5 or not np.allclose(sfreqs, 1000.0):
        raise ValueError("legacy cache sampling rates must be five 1000 Hz entries")
    if not np.isfinite(X).all():
        raise ValueError("legacy cache contains non-finite values")
    matrix_sha = semantic_array_sha256(X)
    if expected_matrix_sha and matrix_sha != expected_matrix_sha.lower():
        raise ValueError(f"legacy matrix SHA mismatch: {matrix_sha} != {expected_matrix_sha}")
    return {
        "shape": list(X.shape),
        "dtype": str(X.dtype),
        "feature_matrix_semantic_sha256": matrix_sha,
        "feature_name_order_sha256": feature_name_order_sha256(names.tolist()),
        "feature_count": int(X.shape[1]),
        "finite": True,
        "channel_names": channels.tolist(),
        "sfreqs": sfreqs.tolist(),
    }


def _validate_audit_against_epoch_manifest(audit: dict, epoch_manifest: dict) -> None:
    expected = _source_hash_map(epoch_manifest)
    actual = _audit_source_hash_map(audit)
    if expected != actual:
        raise ValueError("legacy audit source CNT hashes differ from the verified epoch cache")
    if audit.get("shape") != [600, LEGACY_FEATURE_COUNT]:
        raise ValueError("legacy audit shape mismatch")
    if audit.get("feature_matrix_sha256", "").lower() != LEGACY_FEATURE_MATRIX_SHA256:
        raise ValueError("legacy audit feature matrix SHA mismatch")
    if not all(bool(value) for key, value in audit.get("gates", {}).items()):
        raise ValueError("legacy audit contains a failed provenance gate")


def prepare_verified_legacy_cache(
    *,
    legacy_cache_path: str | Path,
    legacy_audit_path: str | Path,
    epoch_cache_path: str | Path,
    epoch_manifest_path: str | Path,
    output_cache_path: str | Path,
    output_manifest_path: str | Path,
) -> dict:
    """Copy a previously computed matrix only after every reuse gate passes."""

    epoch_manifest = validate_completed_cache_manifest(epoch_cache_path, epoch_manifest_path)
    epoch_cache = load_epoch_cache(epoch_cache_path)
    audit = json.loads(Path(legacy_audit_path).read_text(encoding="utf-8"))
    _validate_audit_against_epoch_manifest(audit, epoch_manifest)
    arrays = _read_npz(legacy_cache_path)
    array_report = validate_legacy_arrays(
        arrays, epoch_cache, expected_matrix_sha=LEGACY_FEATURE_MATRIX_SHA256
    )
    output_arrays = {
        key: arrays[key]
        for key in ("X", "y", "subjects", "feature_names", "channel_names", "sfreqs")
    }
    if "interpolated_bad_channels_by_subject" in arrays:
        output_arrays["interpolated_bad_channels_by_subject"] = arrays[
            "interpolated_bad_channels_by_subject"
        ]
    write_deterministic_npz(output_cache_path, output_arrays)
    manifest = {
        "status": "VERIFIED_REUSED",
        "schema_version": 1,
        "epoch_cache_file_sha256": sha256_file(epoch_cache_path),
        "epoch_cache_semantic_sha256": epoch_manifest["array_semantic_sha256"]["X_epochs"],
        "source_cnt_sha256": _source_hash_map(epoch_manifest),
        "legacy_source_repository": "jameswu8206/bci-lab-project",
        "legacy_source_audit_commit": LEGACY_SOURCE_AUDIT_COMMIT,
        "legacy_audit_file_sha256": sha256_file(legacy_audit_path),
        "legacy_cache_input_file_sha256": sha256_file(legacy_cache_path),
        "legacy_formula_version": LEGACY_FORMULA_VERSION,
        **array_report,
        "cache_file_sha256": sha256_file(output_cache_path),
        "cache_file": str(Path(output_cache_path).name),
    }
    write_json(output_manifest_path, manifest)
    return manifest


def generate_legacy_cache_from_epochs(
    *,
    epoch_cache_path: str | Path,
    epoch_manifest_path: str | Path,
    output_cache_path: str | Path,
    output_manifest_path: str | Path,
) -> dict:
    """Fallback generator using the exact audited formulas in this package."""

    epoch_manifest = validate_completed_cache_manifest(epoch_cache_path, epoch_manifest_path)
    epoch_cache = load_epoch_cache(epoch_cache_path)
    blocks = extract_all_legacy(
        epoch_cache["X_epochs"],
        float(epoch_cache["sfreq"][0]),
        tuple(epoch_cache["channel_names"].astype(str).tolist()),
    )
    matrix, names = blocks["all_legacy"]
    arrays = {
        "X": np.asarray(matrix),
        "y": np.asarray(epoch_cache["y"]),
        "subjects": np.asarray(epoch_cache["subjects"]),
        "feature_names": np.asarray(names, dtype="U64"),
        "channel_names": np.asarray(epoch_cache["channel_names"].astype(str)),
        "sfreqs": np.full(5, float(epoch_cache["sfreq"][0]), dtype=float),
    }
    report = validate_legacy_arrays(arrays, epoch_cache)
    write_deterministic_npz(output_cache_path, arrays)
    manifest = {
        "status": "GENERATED",
        "schema_version": 1,
        "epoch_cache_file_sha256": sha256_file(epoch_cache_path),
        "epoch_cache_semantic_sha256": epoch_manifest["array_semantic_sha256"]["X_epochs"],
        "source_cnt_sha256": _source_hash_map(epoch_manifest),
        "legacy_source_repository": "local exact port of audited reference",
        "legacy_source_audit_commit": LEGACY_SOURCE_AUDIT_COMMIT,
        "legacy_formula_version": LEGACY_FORMULA_VERSION,
        **report,
        "cache_file_sha256": sha256_file(output_cache_path),
        "cache_file": str(Path(output_cache_path).name),
    }
    write_json(output_manifest_path, manifest)
    return manifest


def load_verified_static_cache(
    cache_path: str | Path,
    manifest_path: str | Path,
    epoch_cache_path: str | Path,
    epoch_manifest_path: str | Path,
) -> tuple[dict[str, np.ndarray], dict]:
    """Load a prepared static cache and bind it to the supplied epoch cache."""

    epoch_manifest = validate_completed_cache_manifest(epoch_cache_path, epoch_manifest_path)
    epoch_cache = load_epoch_cache(epoch_cache_path)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("status") not in {"VERIFIED_REUSED", "GENERATED"}:
        raise ValueError("static-cache manifest is not complete")
    if manifest.get("epoch_cache_file_sha256") != sha256_file(epoch_cache_path):
        raise ValueError("static cache is bound to a different epoch cache")
    if manifest.get("epoch_cache_semantic_sha256") != epoch_manifest["array_semantic_sha256"]["X_epochs"]:
        raise ValueError("static cache epoch semantic hash mismatch")
    if manifest.get("cache_file_sha256") != sha256_file(cache_path):
        raise ValueError("static cache file SHA mismatch")
    arrays = _read_npz(cache_path)
    validate_legacy_arrays(
        arrays,
        epoch_cache,
        expected_matrix_sha=(
            LEGACY_FEATURE_MATRIX_SHA256
            if manifest.get("status") == "VERIFIED_REUSED"
            else None
        ),
    )
    return arrays, manifest


def family_static_view(
    arrays: dict[str, np.ndarray],
    family: str,
) -> tuple[np.ndarray, list[str]]:
    """Return one legacy block as an independent family."""

    if family == "coherence":
        indices, names = restricted_coherence_columns(arrays["feature_names"])
        return np.asarray(arrays["X"])[:, indices], names

    ranges = {
        "legacy_bp": (0, 174),
        "hfd": (174 + 2436, 174 + 2436 + 29),
        "kfd": (174 + 2436 + 29, 2668),
    }
    if family not in ranges:
        raise KeyError(family)
    start, end = ranges[family]
    names = arrays["feature_names"].astype(str).tolist()[start:end]
    return np.asarray(arrays["X"])[:, start:end], names
