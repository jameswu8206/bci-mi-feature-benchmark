# Initial read-only audit status

Audited source repository: `jameswu8206/bci-lab-project` at `6c2f7173b66b39434cdfc12face15fc4db911aa7`.

Carried forward conceptually:
- locked preprocessing behavior and S4/S5 special cases
- exact five CNT filenames and SHA-256 provenance
- final 29-channel order
- V3 within-subject outer seed rule `42 + subject`
- V3 nested within inner seed rule `42 + subject*100 + outer_fold`
- inter-subject LOPO / training-subject inner-validation design
- LDA/KNN/SVM grids
- participant-level aggregation logic
- result traceability / metric-recomputation principles

Not carried forward:
- old Git history
- Fisher condition B
- 2,668-feature extraction code
- old SBS stopping at 10
- presentation/PDF assets
- old experimental branches

No reusable epoch time-series cache was found in the source repository; only `implementation/results/features.npz` was repository-visible. A new deterministic epoch cache is therefore required.

Prior ERD diagnostic evidence indicated no separately marked neutral pre-cue interval. The corrected protocol cue is 4 s, not 2 s; this strengthens the requirement to re-audit timing before enabling ERD/ERS, but does not justify treating the cue as neutral.
