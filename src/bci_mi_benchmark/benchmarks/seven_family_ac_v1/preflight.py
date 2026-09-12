"""Static-cache validation, scientific smoke wiring, and cost launch gate."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
from bci_mi_benchmark.data.epoch_cache import load_epoch_cache, validate_completed_cache_manifest
from bci_mi_benchmark.data.provenance import sha256_file, write_json

from .config import (
    BENCHMARK_ID,
    COHERENCE_FEATURE_COUNT,
    EXPECTED_CELLS,
    EXPECTED_RESULT_CELLS,
    EXPECTED_ROWS,
    FAMILIES,
    MODELS,
    TASKS,
)
from .static_cache import (
    LEGACY_FEATURE_MATRIX_SHA256,
    coherence_mask_definition,
    generate_legacy_cache_from_epochs,
    load_verified_static_cache,
    prepare_verified_legacy_cache,
)

MAX_SAFE_EXACT_MODEL_FITS = 100_000_000


def full_sbs_evaluations(feature_count: int) -> int:
    """Initial score plus every candidate removal down to one feature."""

    n = int(feature_count)
    if n < 1:
        raise ValueError("feature count must be positive")
    return n * (n + 1) // 2


def _model_fit_estimates(feature_counts: dict[str, int]) -> dict:
    strict_c_rows = (5 + 25) * len(TASKS) * len(MODELS)
    relaxed_c_rows = strict_c_rows
    result = {}
    for family, count in feature_counts.items():
        evaluations = full_sbs_evaluations(count)
        strict_fits = evaluations * 4 * strict_c_rows
        relaxed_fits = evaluations * relaxed_c_rows
        result[family] = {
            "feature_count": int(count),
            "full_trajectory_evaluations_per_C_row": evaluations,
            "strict_nested_C_model_fits": int(strict_fits),
            "relaxed_C_model_fits": int(relaxed_fits),
            "all_regime_C_model_fits": int(strict_fits + relaxed_fits),
        }
    return result


def run_preflight(
    *,
    epoch_cache_path: str | Path,
    epoch_manifest_path: str | Path,
    split_manifest_path: str | Path,
    static_cache_path: str | Path,
    static_manifest_path: str | Path,
    legacy_cache_path: str | Path | None = None,
    legacy_audit_path: str | Path | None = None,
    prepare_static: bool = False,
    generate_static: bool = False,
    output_path: str | Path,
    probe_steps: int = 1,
) -> dict:
    epoch_manifest = validate_completed_cache_manifest(epoch_cache_path, epoch_manifest_path)
    epoch_cache = load_epoch_cache(epoch_cache_path)
    if prepare_static:
        if generate_static:
            static_manifest = generate_legacy_cache_from_epochs(
                epoch_cache_path=epoch_cache_path,
                epoch_manifest_path=epoch_manifest_path,
                output_cache_path=static_cache_path,
                output_manifest_path=static_manifest_path,
            )
        else:
            if legacy_cache_path is None or legacy_audit_path is None:
                raise ValueError("verified static preparation requires the legacy cache and audit paths")
            static_manifest = prepare_verified_legacy_cache(
                legacy_cache_path=legacy_cache_path,
                legacy_audit_path=legacy_audit_path,
                epoch_cache_path=epoch_cache_path,
                epoch_manifest_path=epoch_manifest_path,
                output_cache_path=static_cache_path,
                output_manifest_path=static_manifest_path,
            )
    _static_arrays, static_manifest = load_verified_static_cache(
        static_cache_path,
        static_manifest_path,
        epoch_cache_path,
        epoch_manifest_path,
    )
    splits = json.loads(Path(split_manifest_path).read_text(encoding="utf-8"))
    if splits.get("cache_file_sha256") != sha256_file(epoch_cache_path):
        raise ValueError("split manifest is not bound to the supplied epoch cache")
    if splits.get("outer_seed") != 42:
        raise ValueError("split manifest must use the frozen seed 42")
    integrated_fixed = 21 + 174 + COHERENCE_FEATURE_COUNT + 29 + 29
    integrated_counts = {
        "min": integrated_fixed + 4 + 3 * 4,
        "max": integrated_fixed + 8 + 3 * 8,
    }
    estimates = {
        "integrated_7": {
            "feature_count_range": [integrated_counts["min"], integrated_counts["max"]],
            "full_trajectory_evaluations_per_C_row": {
                "min": full_sbs_evaluations(integrated_counts["min"]),
                "max": full_sbs_evaluations(integrated_counts["max"]),
            },
            "strict_nested_C_model_fits": {
                "min": full_sbs_evaluations(integrated_counts["min"]) * 4 * 360,
                "max": full_sbs_evaluations(integrated_counts["max"]) * 4 * 360,
            },
            "relaxed_C_model_fits": {
                "min": full_sbs_evaluations(integrated_counts["min"]) * 360,
                "max": full_sbs_evaluations(integrated_counts["max"]) * 360,
            },
            "all_regime_C_model_fits": {
                "min": full_sbs_evaluations(integrated_counts["min"]) * 5 * 360,
                "max": full_sbs_evaluations(integrated_counts["max"]) * 5 * 360,
            },
        }
    }
    production_allowed = all(
        (
            max(item["all_regime_C_model_fits"].values())
            if isinstance(item["all_regime_C_model_fits"], dict)
            else item["all_regime_C_model_fits"]
        ) <= MAX_SAFE_EXACT_MODEL_FITS
        for item in estimates.values()
    )
    report = {
        "benchmark_id": BENCHMARK_ID,
        "status": "PASS",
        "scientific_result": False,
        "production_allowed": bool(production_allowed),
        "production_gate_reason": (
            "exact full SBS fits are within the configured safe gate"
            if production_allowed
            else "exact full SBS exceeds the configured safe gate; no production run should launch"
        ),
        "max_safe_exact_model_fits": MAX_SAFE_EXACT_MODEL_FITS,
        "matrix": {
            "families": list(FAMILIES),
            "component_families": [
                "sensorimotor_bp",
                "csp",
                "fbcsp",
                "legacy_bp",
                "coherence",
                "hfd",
                "kfd",
            ],
            "conditions": ["A", "C"],
            "models": list(MODELS),
            "tasks": list(TASKS),
            "regimes": ["strict_nested", "relaxed"],
            "analyses": ["inter_subject", "within_subject"],
            "expected_cells": EXPECTED_CELLS,
            "expected_result_cells": EXPECTED_RESULT_CELLS,
            "expected_rows": EXPECTED_ROWS,
            "row_breakdown": {"inter_subject": 240, "within_subject": 1200},
        },
        "coherence_mask": coherence_mask_definition(),
        "epoch_cache": {
            "file_sha256": sha256_file(epoch_cache_path),
            "semantic_sha256": epoch_manifest["array_semantic_sha256"]["X_epochs"],
            "shape": epoch_manifest["shape"],
        },
        "static_cache": {
            "file_sha256": sha256_file(static_cache_path),
            "manifest_sha256": sha256_file(static_manifest_path),
            "manifest_status": static_manifest["status"],
            "feature_matrix_sha256": static_manifest["feature_matrix_semantic_sha256"],
            "accepted_previous_matrix_sha256": LEGACY_FEATURE_MATRIX_SHA256,
        },
        "probe_task": (
            "integrated-only production preflight; no standalone feature-family SBS probes "
            "are run or treated as benchmark results"
        ),
        "probe_steps": int(probe_steps),
        "probes": {},
        "full_matrix_C_fit_estimates": estimates,
        "hardware": {
            "platform": platform.platform(),
            "logical_cpu_count": os.cpu_count(),
        },
        "recommendation": {
            "workers": 12,
            "blas_threads_per_worker": 1,
            "gpu": "not used; current MNE/scikit-learn path is CPU-based",
            "reserved_ram_gib": 12,
            "duplicate_run_policy": "single run.lock plus immutable run_id",
        },
    }
    write_json(output_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and cost-gate the seven-family A/C benchmark.")
    parser.add_argument("--epoch-cache", required=True, type=Path)
    parser.add_argument("--epoch-manifest", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--static-cache", required=True, type=Path)
    parser.add_argument("--static-manifest", required=True, type=Path)
    parser.add_argument("--legacy-cache", type=Path)
    parser.add_argument("--legacy-audit", type=Path)
    parser.add_argument("--prepare-static", action="store_true")
    parser.add_argument("--generate-static", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--probe-steps", type=int, default=1)
    args = parser.parse_args()
    report = run_preflight(
        epoch_cache_path=args.epoch_cache,
        epoch_manifest_path=args.epoch_manifest,
        split_manifest_path=args.splits,
        static_cache_path=args.static_cache,
        static_manifest_path=args.static_manifest,
        legacy_cache_path=args.legacy_cache,
        legacy_audit_path=args.legacy_audit,
        prepare_static=args.prepare_static,
        generate_static=args.generate_static,
        output_path=args.output,
        probe_steps=args.probe_steps,
    )
    print(json.dumps({
        "status": report["status"],
        "production_allowed": report["production_allowed"],
        "integrated_7_all_regime_C_model_fits": report["full_matrix_C_fit_estimates"]["integrated_7"]["all_regime_C_model_fits"],
    }, indent=2))


if __name__ == "__main__":
    main()
