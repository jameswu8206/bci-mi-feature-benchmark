# Integrated seven-component A/C benchmark v2 (reduced COH)

This production benchmark evaluates one combined `integrated_7`
representation on the verified 600-epoch, 29-channel cache. The seven named
feature families are component blocks inside that one vector; they are not
separate result families in this run. No standalone COH, BP, CSP, FBCSP, HFD,
or KFD benchmark is executed before the integrated run.

## Frozen coherence representation

The production coherence family is roi13_backbone19_legacy4_coherence_v2.
Central approved this mask as an outcome-independent, project-motivated
engineering reduction for the time-limited rerun. It is not presented as a
preregistered or accuracy-derived electrode selection.

- channels: F3, F4, FC3, FCz, FC4, C3, C4, CP3, CPz, CP4, P3, Pz, P4
- fixed pairs: F3-FC3, FC3-C3, C3-CP3, CP3-P3; F4-FC4, FC4-C4,
  C4-CP4, CP4-P4; F3-F4, FC3-FC4, C3-C4, CP3-CP4, P3-P4; FCz-CPz,
  CPz-Pz; F3-P3, F4-P4, FC3-CP3, FC4-CP4
- four bands: theta [4, 8), alpha [8, 13), low beta [13, 20), and
  high beta [20, 30)
- 76 coherence features
- exact cached legacy formula: scipy.signal.coherence, two-second windows,
  50% overlap, arithmetic mean where low <= frequency < high
- delta and gamma are omitted for tractability; this is not a claim that they
  are biologically irrelevant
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
| coherence | 76 |
| hfd | 29 |
| kfd | 29 |

The production representation is `integrated_7`, with this fixed block order:

1. sensorimotor BP
2. CSP
3. FBCSP
4. legacy BP
5. 13-channel, fixed 19-pair, four-band coherence
6. HFD
7. KFD

The fixed non-CSP/FBCSP portion is 329 features. With the frozen CSP/FBCSP
candidate grid, the integrated vector ranges from 345 to 361 features.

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
reused. The 76 coherence columns are selected only by the frozen channel,
band, pair, and feature-name order definition. The prior unrestricted
468-column run remains a separate incomplete audit artifact and is not mixed
with this reduced benchmark.

The report should describe the mask as outcome-independent and motivated by
the project ROI, canonical MI alpha/beta rhythms, goal-oriented theta, and
distributed connectivity coverage. Scalp coherence is a frequency-specific
functional coupling feature, not a literal anatomical connection; volume
conduction and common-reference effects remain limitations.
