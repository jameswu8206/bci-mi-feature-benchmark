from __future__ import annotations
import numpy as np
from scipy.signal import welch

CHANNELS = ("C3", "C4", "FC3", "FC4", "CP3", "CP4")
BANDS = {"mu": (8.0,13.0), "beta_low": (13.0,20.0), "beta_high": (20.0,30.0)}

def transform(X_epochs: np.ndarray, sfreq: float, channel_names: list[str] | tuple[str, ...]):
    idx = {name: channel_names.index(name) for name in CHANNELS}
    feats, names = [], []
    psd_cache = {}
    for ch in CHANNELS:
        f, p = welch(X_epochs[:, idx[ch], :], fs=sfreq, axis=-1, nperseg=min(int(sfreq*2), X_epochs.shape[-1]))
        psd_cache[ch] = (f, p)
        for band, (lo, hi) in BANDS.items():
            mask = (f >= lo) & (f < hi)
            bp = np.trapezoid(p[..., mask], f[mask], axis=-1)
            feats.append(np.log(bp + 1e-20))
            names.append(f"logBP_{ch}_{band}")
    for band in BANDS:
        c3 = feats[names.index(f"logBP_C3_{band}")]
        c4 = feats[names.index(f"logBP_C4_{band}")]
        feats.append(c4 - c3)
        names.append(f"LAT_C4_minus_C3_{band}")
    return np.column_stack(feats), names
