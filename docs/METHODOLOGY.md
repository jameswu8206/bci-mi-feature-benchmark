# Methodology

## Protocol timing

The corrected acquisition protocol is:

`4 s cue -> 4 s motor imagery`

The cue is not a classifier class. Left and Right classifier epochs begin at their MI event markers and last exactly 4 s. Initial Rest is a separate 160 s continuous block segmented into 40 consecutive 4 s epochs.

This correction does not alter the locked preprocessing or evaluation design.

## ERD/ERS gate

A 4 s cue cannot be assumed to be a neutral baseline. It may contain visual processing, lateralized attention, and motor preparation. ERD/ERS classifier features remain disabled unless a source-recording timing audit identifies a defensible neutral pre-cue interval. The initial Rest block is a different experimental context and must not be silently substituted as trial baseline.

## Strict nested

Inter-subject:
- held-out participant is untouched outer test;
- remaining four participants form outer training;
- inner validation is leave-one-training-participant-out;
- model parameters, CSP/FBCSP parameters, and SBS trajectory point are selected inside outer training;
- selected representation is refit on complete outer training before one outer-test prediction.

Within-subject:
- outer StratifiedKFold(5, shuffle=True, random_state=42) independently for every participant;
- inner StratifiedKFold(4, shuffle=True, random_state=42+subject*100+outer_fold);
- outer test remains untouched.

CSP/FBCSP are supervised and must be fitted separately inside every training split.

## Relaxed

Uses the same persisted outer splits. There is no inner CV. Representation/model/SBS decisions use training/resubstitution Macro-F1 only. The outer test remains untouched until all decisions are frozen.

This is intentionally more overfit-prone than strict nested evaluation and is diagnostic rather than preferred generalization evidence.

## Reproducibility bindings

The completed epoch-cache manifest is bound to the exact cache SHA-256. The persisted outer split manifest is bound to that cache SHA and uses outer seed 42. Scientific result rows record the exact Git commit, run ID, cache SHA-256, split-manifest SHA-256, and split identity. Learned CSP/FBCSP transforms are never materialized globally before cross-validation.
