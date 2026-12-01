"""Heart-rate, HRV and a simple rule-based rhythm classifier."""
import numpy as np

from . import config as C


def rr_intervals(peaks, fs=C.FS_TARGET):
    return np.diff(peaks) / fs  # seconds


def hrv_features(peaks, fs=C.FS_TARGET):
    rr = rr_intervals(peaks, fs)
    if len(rr) < 2:
        return dict(hr_bpm=np.nan, sdnn_ms=np.nan, rmssd_ms=np.nan, pnn50=np.nan, rr_cv=np.nan, n_beats=len(peaks))
    drr = np.diff(rr)
    return dict(
        hr_bpm=60.0 / rr.mean(),
        sdnn_ms=1e3 * rr.std(ddof=1),
        rmssd_ms=1e3 * np.sqrt(np.mean(drr ** 2)),
        pnn50=100.0 * np.mean(np.abs(drr) > 0.05),
        rr_cv=rr.std(ddof=1) / rr.mean(),
        n_beats=len(peaks),
    )


def rule_based_rhythm(feats, irregular_cv=0.15):
    """Returns one of: insufficient data / irregular rhythm / bradycardia / tachycardia / normal sinus rhythm."""
    if not np.isfinite(feats["hr_bpm"]) or feats["n_beats"] < 5:
        return "insufficient data"
    if feats["rr_cv"] > irregular_cv:
        return "irregular rhythm (possible arrhythmia)"
    if feats["hr_bpm"] < C.BRADY_BPM:
        return "bradycardia"
    if feats["hr_bpm"] > C.TACHY_BPM:
        return "tachycardia"
    return "normal sinus rhythm"
