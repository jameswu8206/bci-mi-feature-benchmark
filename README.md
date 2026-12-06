# EEG Motor-Imagery BCI: Leakage-Safe Feature Benchmark

A research-grade Python pipeline that decodes **motor imagery (MI)** from 29-channel EEG (Rest vs Left-hand vs Right-hand imagery) and asks a narrow question honestly: *do MI-specific features (sensorimotor band power, CSP, FBCSP) beat a generic feature baseline when every fitted step is kept strictly inside the training data?*

Built for my Brain & AI Tech Lab (NYCU) project on a 5-participant dataset (600 epochs, 1000 Hz, NeuroScan/CURRY). Raw EEG is not included in this repository.

![Representation comparison](figures/synthesis/02_representation_comparison_left_right.png)

## What I built

- **Locked preprocessing** with MNE-Python: montage, interpolation, Cz re-reference, extended-Infomax ICA, ICLabel artifact rejection (eye/muscle ≥ 0.90).
- **Feature families**: sensorimotor band power (mu/beta), CSP, FBCSP, plus integrated 7-family representations.
- **Classifiers**: LDA, KNN, SVM; **feature selection**: sequential backward selection (SBS) down to one feature with a deterministic tie rule.
- **Two evaluation regimes**: strict **nested CV** (scaling, CSP filters, hyper-parameters, and SBS fitted only on outer-training folds) vs a relaxed single-level CV, to measure optimistic bias directly.
- **Two generalization settings**: within-subject 5-fold and inter-subject leave-one-participant-out.
- **Provenance & leakage gates**: every result row records train/test indices, fit-scope hashes, split-manifest SHA-256, and git commit; `validation/leakage_checks.py` rejects runs where test data touched any fit.
- **Tests**: 11 test modules (splits, SBS, CSP fit scope, runner boundaries, result schema). About 9k lines of Python.
- **Outputs**: 4,320 result rows (4 tasks × 2 regimes × 2 analyses × 3 feature families × 3 models × folds) plus publication figures in `figures/synthesis/`.

## Key findings (Macro-F1, Left vs Right, strict nested, Condition A)

| Feature family | Within-subject | Inter-subject (LOPO) |
|---|---:|---:|
| Sensorimotor band power | **0.582** | **0.525** |
| CSP | 0.559 | 0.458 |
| FBCSP | 0.538 | 0.478 |
| Integrated 7-family | 0.541 | 0.483 |

- Left-vs-Right MI is **near chance** for most participants; one participant (S2) reaches **0.74** within-subject. Rest-vs-MI is much easier (around 0.9 in the earlier V3 analysis).
- Simple sensorimotor band power was the most robust representation; CSP/FBCSP did not help with 80 training epochs per class.
- SBS (Condition C) did **not** improve untouched-test scores over using all features (7-family: 0.530 vs 0.541 within-subject).
- Strict nested and relaxed CV gave similar means here (0.559 vs 0.552). The protocol exists so that this claim can be checked instead of assumed.

**Takeaway:** the contribution is a reproducible, leakage-audited workflow and an honest negative result on a small dataset, not a high-accuracy decoder.

## Skills shown

`Python` · `MNE-Python` · `EEG signal processing` · `ICA` · `CSP / FBCSP` · `scikit-learn` · `Nested cross-validation` · `Experiment provenance` · `pytest`

---

## Primary endpoint

Does a compact MI-specific representation improve held-out Left-vs-Right MI decoding relative to the validated strict nested V3 baseline?

## Protocol

Per participant:

- Initial Rest: 160 s continuous, segmented into 40 × 4 s classifier epochs.
- 40 Left-MI trials.
- 40 Right-MI trials.
- Each MI trial: 4 s cue followed by 4 s motor imagery.
- The cue is not a classifier class.
- Classifier epochs are therefore 40 Rest + 40 Left + 40 Right = 120 epochs per participant.
- All three classifier classes use 4 s epochs.

Across 5 participants: 600 classifier epochs.

## Locked preprocessing

- NeuroScan / CURRY, 1000 Hz.
- Source CNTs already have CURRY 0.5–50 Hz, 4th-order Butterworth filtering.
- Do not apply another broad 1–45 Hz preprocessing filter.
- Explicit channel typing.
- Drop A1 / A2 / Trigger.
- `standard_1020` montage.
- S5 O2 interpolation before rereference/ICA.
- Cz rereference, then drop Cz.
- Extended Infomax ICA.
- S4: ICA fit begins at 20 s; learned decomposition is applied to the complete recording.
- Reject ICLabel components with eye >= 0.90 or muscle >= 0.90.
- Drop EOG after ICA.
- Final analysis EEG channels: 29.

## Feature families

- sensorimotor BP: C3/C4/FC3/FC4/CP3/CP4 × 8–13, 13–20, 20–30 Hz, plus documented C4-C3 lateralization terms
- CSP: 8–30 Hz, candidate components 4/6/8
- FBCSP: 8–13, 13–20, 20–30 Hz
- ERD/ERS: disabled unless timing audit finds a defensible trial-level baseline

The corrected protocol uses a **4 s cue**. A cue window must not be silently treated as neutral baseline because it may contain visual processing, lateralized attention, or motor preparation.

## Conditions

- A = all representation features
- C = direct SBS from all features to one

SBS tie rule:
- evaluate the complete trajectory down to one feature;
- choose maximum selection Macro-F1;
- if trajectory maxima tie, choose the smallest subset;
- if candidate removals tie within a step, use stable current feature order.

## Evaluation

Run both:
1. strict nested
2. relaxed single-level outer-fivefold

Outer test data must not influence scaling, filtering parameters, CSP/FBCSP filters, model selection, SBS, or final fitting.

See `docs/METHODOLOGY.md`, `docs/TRACEABILITY.md`, and `docs/RUNBOOK.md`.
