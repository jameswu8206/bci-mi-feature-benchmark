# BCI MI Feature Benchmark

Follow-up to [bci-lab-project](https://github.com/jameswu8206/bci-lab-project). The first project found Left-vs-Right MI near chance with generic features (band power, coherence, fractal dimensions). This repo tests the obvious next question: **do MI-specific representations (sensorimotor band power, CSP, FBCSP) fix that?**

**Result: no.** On the same 5-subject / 600-epoch dataset, none of the representations (alone or combined) gets Left-vs-Right clearly above chance under strict nested evaluation, within-subject or across participants.

![representation comparison](figures/synthesis/02_representation_comparison_left_right.png)

More figures: [`figures/synthesis/`](figures/synthesis/) (task difficulty, SBS effect, within vs inter-subject transfer, per-participant variability, nested vs relaxed evaluation). Flat result tables: [`results/integrated_3_bundled/`](results/integrated_3_bundled/) (1,440 split-level rows, full SBS trajectories).

## What changed vs. the first project

- Learned spatial filters (CSP / FBCSP) are fitted **inside** each training fold only; tests in `tests/test_learned_fit_scope.py` and `tests/test_runner_boundaries.py` check that outer test data never reaches scaling, filter fitting, selection or final fitting.
- Every configuration is run under both **strict nested** and a **relaxed single-level** 5-fold regime, so the gap between the two is visible instead of hidden.
- Cue window is not treated as a neutral baseline (see protocol below), so ERD/ERS features stay disabled.

## Demo

```bash
pip install numpy scipy scikit-learn mne mne-icalabel pyyaml pytest
PYTHONPATH=src python -m pytest -q          # 25 passed
PYTHONPATH=src python -c "from bci_mi_benchmark.smoke import run_smoke; print(run_smoke()['status'])"
```

The smoke run uses **synthetic** data (a 10 Hz component added to C4 for one class) to check wiring end to end: feature transform → LDA → disjoint train/test check. It reports `PASS` with 21 sensorimotor features; it is not a scientific result. The real runs need the private EEG epoch cache (`data_manifest/`) and were done on the lab PC.

## Status / honesty notes

- `docs/RESULTS.md` still says "no result recorded yet"; it was not updated after the runs. The published figures and `results/` tables are the actual outputs.
- Built with AI coding assistants; methodology, traceability and runbook docs in `docs/` are part of that workflow.

---

## Original protocol notes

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
