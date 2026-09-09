# Runbook

1. Materialize this repository at the exact accepted commit.
2. Put the five original CNT files outside Git in a local data directory.
3. Verify each CNT SHA-256 against `data_manifest/source_manifest.json`.
4. Create the deterministic epoch cache without resampling.
5. Verify expected cache shape `(600, 29, 4000)`, channel order, labels, and cache SHA.
6. Validate the completed cache manifest, then generate one persisted outer split manifest shared by nested and relaxed runs with exact outer seed 42.
7. Micro-smoke: one task × one feature family × one model × one outer fold, passing the exact accepted Git commit SHA to the runner.
8. Validate leakage boundaries, prediction metrics, and SBS full trajectory.
9. Benchmark 4/8/12/16 workers while preventing nested BLAS/process oversubscription.
10. Only after Central accepts the real-data micro-smoke, run strict nested matrix and validate.
11. Then run relaxed matrix and validate saturation/ties.
12. Generate comparison files and scientific Matplotlib plots.
13. Stop; do not automatically expand the method family.

ERD/ERS remains disabled unless the timing audit proves a neutral pre-cue baseline. The protocol cue is 4 s.


Committed CLI gates:
- Cache build: `python -m bci_mi_benchmark.data.epoch_cache --cnt-dir <CNT_DIR> --source-manifest data_manifest/source_manifest.json --output <CACHE_NPZ> --manifest <COMPLETED_CACHE_MANIFEST>`
- Split manifest: `python -m bci_mi_benchmark.evaluation.splits --cache <CACHE_NPZ> --cache-manifest <COMPLETED_CACHE_MANIFEST> --output <SPLITS_JSON> --expected-cache-sha256 <CACHE_SHA256>`
- Benchmark/micro-smoke: `python -m bci_mi_benchmark.evaluation.runner --cache <CACHE_NPZ> --cache-manifest <COMPLETED_CACHE_MANIFEST> --splits <SPLITS_JSON> --output <RESULTS_JSONL> --validation <VALIDATION_JSON> --git-commit <EXACT_40_HEX_SHA> ...`

Do not begin the full 4,320-row matrix until the real-data one-fold micro-smoke has passed and Central has accepted it.
