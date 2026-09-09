# BCI MI Feature Benchmark

Clean experiment repository for compact motor-imagery-specific EEG representations.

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
