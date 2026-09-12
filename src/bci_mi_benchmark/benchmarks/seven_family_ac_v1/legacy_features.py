"""Authoritative legacy BP/coherence/HFD/KFD feature formulas.

The formulas and feature order mirror the audited reference implementation at
``jameswu8206/bci-lab-project`` commit ``6c2f7173...``.  This module is kept
isolated so the current compact-family implementation is not changed.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.signal import coherence, welch

LEGACY_FORMULA_VERSION = "reference-6c2f7173-bp-coh-hfd-kfd-v1"
LEGACY_BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta_low": (13.0, 20.0),
    "beta_high": (20.0, 30.0),
    "gamma": (30.0, 45.0),
}


def extract_legacy_bp(
    epochs_data: np.ndarray,
    sfreq: float,
    channel_names: tuple[str, ...] | list[str],
    bands=LEGACY_BANDS,
):
    """Welch band power: 2-second window, trapezoid, low-inclusive bands."""

    nperseg = int(2 * sfreq)
    freqs, psd = welch(epochs_data, fs=sfreq, nperseg=nperseg, axis=-1)
    band_power_list = []
    for _, (low, high) in bands.items():
        mask = (freqs >= low) & (freqs < high)
        band_power_list.append(np.trapezoid(psd[:, :, mask], freqs[mask], axis=2))
    bp = np.stack(band_power_list, axis=2)
    features = bp.reshape(epochs_data.shape[0], -1)
    names = [f"BP_{ch}_{band}" for ch in channel_names for band in bands]
    return features, names


def extract_coherence(
    epochs_data: np.ndarray,
    sfreq: float,
    channel_names: tuple[str, ...] | list[str],
    bands=LEGACY_BANDS,
    window_sec: float = 2.0,
):
    """Pairwise magnitude-squared coherence averaged over six legacy bands."""

    n_channels = epochs_data.shape[1]
    nperseg = int(window_sec * sfreq)
    features = []
    names = []
    for ch1, ch2 in combinations(range(n_channels), 2):
        freqs, coh = coherence(
            epochs_data[:, ch1, :],
            epochs_data[:, ch2, :],
            fs=sfreq,
            nperseg=nperseg,
            noverlap=nperseg // 2,
            axis=-1,
        )
        for band, (low, high) in bands.items():
            mask = (freqs >= low) & (freqs < high)
            features.append(np.mean(coh[:, mask], axis=1))
            names.append(f"COH_{channel_names[ch1]}_{channel_names[ch2]}_{band}")
    return np.column_stack(features), names


def extract_hfd(
    epochs_data: np.ndarray,
    channel_names: tuple[str, ...] | list[str],
    kmax: int = 10,
):
    """Higuchi fractal dimension using the audited reference loop."""

    n_epochs, n_channels = epochs_data.shape[:2]
    result = np.zeros((n_epochs, n_channels), dtype=float)
    for epoch_idx in range(n_epochs):
        for ch_idx in range(n_channels):
            signal = epochs_data[epoch_idx, ch_idx, :]
            n = len(signal)
            lengths = []
            for k in range(1, kmax + 1):
                shifted_lengths = []
                for m in range(k):
                    n_max = int(np.floor((n - 1 - m) / k))
                    if n_max < 1:
                        continue
                    length = 0.0
                    for i in range(1, n_max + 1):
                        length += abs(signal[m + i * k] - signal[m + (i - 1) * k])
                    normalization = (n - 1) / (n_max * k)
                    shifted_lengths.append(length * normalization / k)
                lengths.append(np.mean(shifted_lengths))
            k_values = np.arange(1, kmax + 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                slope, _ = np.polyfit(np.log(1.0 / k_values), np.log(lengths), 1)
            result[epoch_idx, ch_idx] = slope
    return result, [f"HFD_{ch}" for ch in channel_names]


def extract_kfd(
    epochs_data: np.ndarray,
    channel_names: tuple[str, ...] | list[str],
):
    """Katz fractal dimension using the audited reference formula."""

    n_epochs, n_channels = epochs_data.shape[:2]
    result = np.zeros((n_epochs, n_channels), dtype=float)
    for epoch_idx in range(n_epochs):
        for ch_idx in range(n_channels):
            signal = epochs_data[epoch_idx, ch_idx, :]
            curve_length = np.sum(np.abs(np.diff(signal)))
            distance = np.max(np.abs(signal - signal[0]))
            n_steps = len(signal) - 1
            if curve_length == 0 or distance == 0:
                value = 0.0
            else:
                value = np.log10(n_steps) / (
                    np.log10(n_steps) + np.log10(distance / curve_length)
                )
            result[epoch_idx, ch_idx] = value
    return result, [f"KFD_{ch}" for ch in channel_names]


def extract_all_legacy(
    epochs_data: np.ndarray,
    sfreq: float,
    channel_names: tuple[str, ...] | list[str],
):
    """Compute the four legacy families in the reference feature order."""

    bp, bp_names = extract_legacy_bp(epochs_data, sfreq, channel_names)
    coh, coh_names = extract_coherence(epochs_data, sfreq, channel_names)
    hfd, hfd_names = extract_hfd(epochs_data, channel_names)
    kfd, kfd_names = extract_kfd(epochs_data, channel_names)
    matrix = np.hstack([bp, coh, hfd, kfd])
    names = bp_names + coh_names + hfd_names + kfd_names
    return {
        "legacy_bp": (bp, bp_names),
        "coherence": (coh, coh_names),
        "hfd": (hfd, hfd_names),
        "kfd": (kfd, kfd_names),
        "all_legacy": (matrix, names),
    }
