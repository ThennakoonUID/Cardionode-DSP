"""Synthetic ECG generator for unit tests, demos and quick experiments."""
import numpy as np

from . import config as C


def _beat(t):
    g = lambda a, mu, s: a * np.exp(-0.5 * ((t - mu) / s) ** 2)
    return (g(0.12, -0.20, 0.025) + g(-0.10, -0.04, 0.010) + g(1.00, 0.0, 0.012)
            + g(-0.20, 0.035, 0.010) + g(0.30, 0.25, 0.045))  # P, Q, R, S, T (mV)


def synthetic_ecg(duration_s=20, hr_bpm=72, fs=C.FS_TARGET, rr_jitter=0.02,
                  noise_mv=0.0, mains_mv=0.0, wander_mv=0.0, seed=0):
    """Returns (ecg_mv, true_r_sample_indices)."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * fs)
    x = np.zeros(n)
    t_loc = np.arange(-int(0.4 * fs), int(0.6 * fs)) / fs
    beat = _beat(t_loc)
    r_idx, t = [], 0.5
    while t < duration_s - 0.7:
        i = int(round(t * fs))
        lo = i - int(0.4 * fs)
        x[lo:lo + len(beat)] += beat
        r_idx.append(i)
        t += (60.0 / hr_bpm) * (1 + rng.normal(0, rr_jitter))
    tt = np.arange(n) / fs
    x += noise_mv * rng.standard_normal(n)
    x += mains_mv * np.sin(2 * np.pi * C.MAINS_HZ * tt)
    x += wander_mv * np.sin(2 * np.pi * 0.25 * tt)
    return x, np.array(r_idx)
