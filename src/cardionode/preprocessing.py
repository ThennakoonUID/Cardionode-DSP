"""Digital pre-processing: resample, band-pass, mains notch, baseline removal."""
import numpy as np
from scipy import signal
from scipy.ndimage import median_filter

from . import config as C


def resample_to(x, fs_in: float, fs_out: float = C.FS_TARGET):
    x = np.asarray(x, dtype=float)
    if fs_in == fs_out:
        return x
    from math import gcd
    g = gcd(int(round(fs_in)), int(round(fs_out)))
    return signal.resample_poly(x, int(round(fs_out)) // g, int(round(fs_in)) // g)


def bandpass(x, fs=C.FS_TARGET, low=0.5, high=40.0, order=4):
    sos = signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def notch(x, fs=C.FS_TARGET, f0=C.MAINS_HZ, q=30.0):
    b, a = signal.iirnotch(f0, q, fs=fs)
    return signal.filtfilt(b, a, x)


def remove_baseline_median(x, fs=C.FS_TARGET, w1=0.2, w2=0.6):
    """Classic two-stage median filter baseline estimate (200 ms then 600 ms)."""
    k1 = int(w1 * fs) | 1
    k2 = int(w2 * fs) | 1
    base = median_filter(median_filter(x, size=k1, mode="nearest"), size=k2, mode="nearest")
    return x - base


def preprocess(x, fs_in, fs_out=C.FS_TARGET, band=(0.5, 40.0), mains=True, baseline=False):
    """Full digital stage. Returns a signal at fs_out."""
    y = resample_to(x, fs_in, fs_out)
    if mains:
        y = notch(y, fs_out)
    y = bandpass(y, fs_out, *band)
    if baseline:
        y = remove_baseline_median(y, fs_out)
    return y


def windows(x, fs=C.FS_TARGET, win_s=10.0, step_s=5.0):
    """Split into fixed windows (n_windows, win_len). Short signals return an empty array."""
    n, s = int(win_s * fs), int(step_s * fs)
    if len(x) < n:
        return np.empty((0, n))
    return np.stack([x[i:i + n] for i in range(0, len(x) - n + 1, s)])
