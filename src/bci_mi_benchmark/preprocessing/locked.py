from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from bci_mi_benchmark.constants import (
    DROP_CHANNELS, EOG_CHANNELS, EVENT_ID, EPOCH_DURATION_S,
    N_EPOCHS_PER_CLASS, TRIGGER_LEFT, TRIGGER_REST, TRIGGER_RIGHT,
    ICA_FIT_START_SECONDS_BY_SUBJECT, INTERPOLATED_BAD_CHANNELS_BY_SUBJECT
)

@dataclass(frozen=True)
class PreprocessMetadata:
    subject: int
    source_file: str
    sfreq: float
    channel_names: tuple[str, ...]
    ica_fit_start_s: float
    interpolated_bad_channels: tuple[str, ...]
    removed_ica_components: tuple[int, ...]
    protocol_cue_duration_s: float = 4.0
    protocol_mi_duration_s: float = 4.0
    epoch_duration_s: float = 4.0

def preprocess_cnt(file_path: str | Path, subject: int):
    import mne
    from mne.preprocessing import ICA
    from mne_icalabel.iclabel import iclabel_label_components

    file_path = Path(file_path)
    raw = mne.io.read_raw_cnt(
        file_path,
        eog=list(EOG_CHANNELS),
        misc=list(DROP_CHANNELS),
        preload=True,
    )
    raw.drop_channels(list(DROP_CHANNELS))
    raw.set_montage(mne.channels.make_standard_montage("standard_1020"), on_missing="ignore")

    bad_channels = list(INTERPOLATED_BAD_CHANNELS_BY_SUBJECT.get(subject, ()))
    if bad_channels:
        raw.info["bads"] = bad_channels
        raw.interpolate_bads(reset_bads=True)

    # CNTs already have CURRY 0.5–50 Hz 4th-order Butterworth preprocessing.
    raw.set_eeg_reference(ref_channels=["Cz"])
    raw.drop_channels(["Cz"])

    ica_fit_start = float(ICA_FIT_START_SECONDS_BY_SUBJECT.get(subject, 0.0))
    raw_for_ica = raw.copy()
    if ica_fit_start:
        raw_for_ica.crop(tmin=ica_fit_start)

    ica = ICA(
        n_components=None,
        random_state=42,
        method="infomax",
        fit_params={"extended": True},
        max_iter="auto",
    )
    ica.fit(raw_for_ica, picks="eeg")
    probabilities = iclabel_label_components(raw_for_ica, ica, inplace=True)
    bad_indices = [
        i for i, probs in enumerate(probabilities)
        if float(probs[1]) >= 0.90 or float(probs[2]) >= 0.90
    ]
    ica.exclude = bad_indices
    ica.apply(raw)
    raw.drop_channels(list(EOG_CHANNELS))

    annotation_event_id = {"18": TRIGGER_REST, "31": TRIGGER_LEFT, "32": TRIGGER_RIGHT}
    events, _ = mne.events_from_annotations(raw, event_id=annotation_event_id)

    rest_starts = events[events[:, 2] == TRIGGER_REST]
    if len(rest_starts) != 1:
        raise ValueError(f"Expected one Rest-start trigger, found {len(rest_starts)}")
    samples_per_epoch = int(round(EPOCH_DURATION_S * raw.info["sfreq"]))
    rest_events = np.asarray([
        [int(rest_starts[0, 0] + i * samples_per_epoch), 0, TRIGGER_REST]
        for i in range(N_EPOCHS_PER_CLASS)
    ], dtype=int)

    left_events = events[events[:, 2] == TRIGGER_LEFT]
    right_events = events[events[:, 2] == TRIGGER_RIGHT]
    if len(left_events) != 40 or len(right_events) != 40:
        raise ValueError(f"Expected 40 Left and 40 Right MI events, got {len(left_events)}, {len(right_events)}")

    epoch_events = np.vstack([rest_events, left_events, right_events])
    epoch_events = epoch_events[np.argsort(epoch_events[:, 0])]
    tmax = EPOCH_DURATION_S - 1.0 / raw.info["sfreq"]
    epochs = mne.Epochs(
        raw, epoch_events, event_id=EVENT_ID,
        tmin=0.0, tmax=tmax, baseline=None, picks="eeg", preload=True,
    )

    meta = PreprocessMetadata(
        subject=subject,
        source_file=str(file_path.resolve()),
        sfreq=float(epochs.info["sfreq"]),
        channel_names=tuple(epochs.ch_names),
        ica_fit_start_s=ica_fit_start,
        interpolated_bad_channels=tuple(bad_channels),
        removed_ica_components=tuple(int(i) for i in bad_indices),
    )
    return epochs, meta
