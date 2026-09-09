import json
from pathlib import Path
import numpy as np
import pytest

from bci_mi_benchmark.data.epoch_cache import write_deterministic_npz, verify_source_files
from bci_mi_benchmark.data.provenance import sha256_file


def test_deterministic_npz_has_stable_file_sha(tmp_path):
    arrays = {
        "b": np.arange(12, dtype=np.int16).reshape(3,4),
        "a": np.asarray(["x","y"], dtype="U2"),
    }
    p1 = tmp_path / "one.npz"
    p2 = tmp_path / "two.npz"
    write_deterministic_npz(p1, arrays)
    write_deterministic_npz(p2, arrays)
    assert sha256_file(p1) == sha256_file(p2)
    with np.load(p1, allow_pickle=False) as z:
        assert np.array_equal(z["b"], arrays["b"])
        assert np.array_equal(z["a"], arrays["a"])


def test_verify_source_files_checks_hash_before_preprocessing(tmp_path):
    entries = []
    for subject in range(1, 6):
        p = tmp_path / f"s{subject}.cnt"
        p.write_bytes(f"subject-{subject}".encode())
        entries.append({"subject": subject, "filename": p.name, "sha256": sha256_file(p)})
    manifest = {"source_cnt_files": entries}
    verified = verify_source_files(tmp_path, manifest)
    assert [x[0] for x in verified] == [1,2,3,4,5]
    (tmp_path / "s3.cnt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="S3 CNT SHA-256 mismatch"):
        verify_source_files(tmp_path, manifest)


def test_completed_cache_manifest_binds_exact_cache_sha(tmp_path):
    from bci_mi_benchmark.constants import FINAL_CHANNELS
    from bci_mi_benchmark.data.epoch_cache import validate_completed_cache_manifest

    cache = tmp_path / "cache.npz"
    cache.write_bytes(b"deterministic-cache-placeholder")
    manifest = {
        "status": "COMPLETE",
        "cache_file_sha256": sha256_file(cache),
        "shape": [600, 29, 4000],
        "sampling_rate_hz": 1000.0,
        "channel_order": list(FINAL_CHANNELS),
        "class_counts_per_subject": {"rest": 40, "left": 40, "right": 40},
        "subjects": [1,2,3,4,5],
        "resampled": False,
    }
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps(manifest), encoding="utf-8")
    assert validate_completed_cache_manifest(cache, mp)["status"] == "COMPLETE"
    cache.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="cache SHA-256 mismatch"):
        validate_completed_cache_manifest(cache, mp)
