# Integrated seven-component A/C benchmark v1

This production benchmark evaluates one combined `integrated_7`
representation on the verified 600-epoch, 29-channel cache. The seven named
feature families are component blocks inside that one vector; they are not
separate result families in this run. No standalone COH, BP, CSP, FBCSP, HFD,
or KFD benchmark is executed before the integrated run.

## Frozen coherence representation

The primary coherence family is roi13_legacy6_coherence_v1:

- channels: F3, F4, FC3, FCz, FC4, C3, C4, CP3, CPz, CP4, P3, Pz, P4
- all 78 unordered channel pairs
- all six audited bands: delta [1, 4), theta [4, 8), alpha [8, 13),
  low beta [13, 20), high beta [20, 30), and gamma [30, 45)
- 468 coherence features
- exact cached legacy formula: scipy.signal.coherence, two-second windows,
  50% overlap, arithmetic mean where low <= frequency < high
- no pair/band filtering from previous same-dataset SBS results
- no interpolation or substitutions

The coherence block is projected by exact feature name from the verified
2,668-column static cache. Unchanged legacy calculations are therefore
reused, with the original cache SHA and source audit gates preserved.

## Integrated component blocks

The seven component blocks are:

| family | feature count or candidate grid |
| --- | --- |
| sensorimotor_bp | 21 |
| csp | 4, 6, or 8 components |
| fbcsp | 12, 18, or 24 features |
| legacy_bp | 174 |
| coherence | 468 |
| hfd | 29 |
| kfd | 29 |

The production representation is `integrated_7`, with this fixed block order:

1. sensorimotor BP
2. CSP
3. FBCSP
4. legacy BP
5. 13-channel, six-band coherence
6. HFD
7. KFD

The fixed non-CSP/FBCSP portion is 721 features. With the frozen CSP/FBCSP
candidate grid, the integrated vector ranges from 737 to 753 features.

## Evaluation contract

The complete matrix contains only:

families: integrated_7
regimes: strict_nested, relaxed
analyses: inter_subject, within_subject
tasks: left_right, rest_left, rest_right, three_class
models: KNN, LDA, SVM
conditions: A, C
outer splits: 5 inter-subject LOPO + 25 within-subject splits

The seven components are evaluated together for every A/C pair. The row count
is:

- inter-subject: `2 regimes × 4 tasks × 3 models × 2 conditions × 5 splits = 240`
- within-subject: `2 regimes × 4 tasks × 3 models × 2 conditions × 25 splits = 1,200`
- total: `1,440` outer-test result rows (`48` A/C-paired configuration cells,
  `96` condition-specific cells)

Condition A selects representation and model parameters using only the
allowed training-side data and retains the complete selected representation.
Condition C inherits A's exact representation and model parameters, then
performs exact SBS from all A features down to one. The trajectory uses
selection Macro-F1, chooses the smallest subset among tied maxima, and uses
stable feature order for tied removals. There is no Fisher stage.

Strict nested selection uses four inner folds inside outer training.
Relaxed selection uses outer-training resubstitution only. The outer test is
untouched until final refit and scoring. CSP/FBCSP are refit only within their
allowed training partition.

## Performance and checkpointing

The production run uses one process pool with at most 12 workers, one BLAS/
OpenMP numerical thread per worker, and no nested model parallelism. The
worker unit is one regime/analysis/task/outer split bundle and handles all
three models and both conditions so the integrated representation is fit once
per allowed scope rather than rerunning one component family at a time.

The RTX 3090 is not used by the current MNE/scikit-learn scientific path.
The run keeps RAM headroom to avoid paging. run.lock, immutable run IDs,
outer-row checkpoints, and per-SBS-step checkpoints prevent duplicate or
irrecoverable work. A resume is accepted only when all provenance hashes and
the frozen configuration match.

The flat export records split-level accuracy and Macro-F1, selected feature
indices and names, retained subsets, and every SBS trajectory step with the
resolved removed-feature name. Raw JSONL rows and per-job SBS checkpoint
histories remain available for detailed audit.

## Reuse boundary

Only deterministic values fixed by the EEG cache, fixed feature formulas, and
verified provenance may be reused: the locked epoch cache and the audited
legacy BP/coherence/HFD/KFD feature values and names. The integrated CSP and
FBCSP blocks are refit inside each allowed training partition.

No previous accuracy, fitted scaler or classifier, selected model parameter,
selected subset, SBS history/frequency, or result-derived feature mask is
reused. The 468 coherence columns are selected only by the frozen channel,
band, pair, and feature-name order definition.
