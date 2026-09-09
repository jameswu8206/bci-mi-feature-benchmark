# Runbook

1. Materialize this repository at the exact accepted commit.
2. Put the five original CNT files outside Git in a local data directory.
3. Verify each CNT SHA-256 against `data_manifest/source_manifest.json`.
4. Create the deterministic epoch cache without resampling.
5. Verify expected cache shape `(600, 29, 4000)`, channel order, labels, and cache SHA.
6. Generate one persisted outer split manifest shared by nested and relaxed runs.
7. Micro-smoke: one task × one feature family × one model × one outer fold.
8. Validate leakage boundaries, prediction metrics, and SBS full trajectory.
9. Benchmark 4/8/12/16 workers while preventing nested BLAS/process oversubscription.
10. Run strict nested matrix and validate.
11. Run relaxed matrix and validate saturation/ties.
12. Generate comparison files and scientific Matplotlib plots.
13. Stop; do not automatically expand the method family.

ERD/ERS remains disabled unless the timing audit proves a neutral pre-cue baseline. The protocol cue is 4 s.
