"""Simple signal-quality index (SQI) so the app can warn before predicting."""
import numpy as np
from scipy import signal

from . import config as C


def signal_quality(x, fs=C.FS_TARGET, sat_level=None):
    x = np.asarray(x, dtype=float)
    out = {}
    out["flatline_frac"] = float(np.mean(np.abs(np.diff(x)) < 1e-9))
    lim = sat_level if sat_level is not None else np.max(np.abs(x))
    out["saturation_frac"] = float(np.mean(np.abs(x) >= 0.999 * lim)) if sat_level else 0.0
    f, p = signal.welch(x, fs=fs, nperseg=min(len(x), 4 * fs))
    qrs = p[(f >= 5) & (f <= 15)].sum()
    total = p[(f >= 0.5) & (f <= 40)].sum() + 1e-12
    noise = p[(f >= 40) & (f <= fs / 2)].sum()
    out["qrs_band_ratio"] = float(qrs / total)
    out["hf_noise_ratio"] = float(noise / (total + noise))
    ok = out["flatline_frac"] < 0.2 and out["saturation_frac"] < 0.05 and out["hf_noise_ratio"] < 0.5
    out["acceptable"] = bool(ok)
    return out
