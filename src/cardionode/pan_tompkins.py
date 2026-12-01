"""Pan-Tompkins QRS detector (adaptive thresholds), written for teaching/clarity."""
import numpy as np
from scipy import signal

from . import config as C


def pan_tompkins(x, fs=C.FS_TARGET, return_stages=False):
    """Detect R peaks. Returns sample indices (and intermediate stages if asked)."""
    x = np.asarray(x, dtype=float)
    # 1) band-pass 5-15 Hz
    sos = signal.butter(2, [5, 15], btype="bandpass", fs=fs, output="sos")
    bp = signal.sosfiltfilt(sos, x)
    # 2) derivative (5-point), 3) squaring
    d = np.convolve(bp, np.array([1, 2, 0, -2, -1]) * fs / 8.0, mode="same")
    sq = d ** 2
    # 4) moving-window integration (150 ms)
    w = max(1, int(0.150 * fs))
    mwi = np.convolve(sq, np.ones(w) / w, mode="same")

    # 5) adaptive thresholding on MWI peaks
    min_dist = int(0.200 * fs)
    cand, _ = signal.find_peaks(mwi, distance=min_dist)
    if len(cand) == 0:
        return (np.array([], dtype=int), dict(bp=bp, mwi=mwi)) if return_stages else np.array([], dtype=int)

    init = mwi[: int(2 * fs)]
    spki, npki = 0.25 * (init.max() if len(init) else mwi.max()), 0.5 * np.median(mwi)
    thr = npki + 0.25 * (spki - npki)
    peaks, last = [], -10 ** 9
    for p in cand:
        if mwi[p] > thr and (p - last) > min_dist:
            spki = 0.125 * mwi[p] + 0.875 * spki
            peaks.append(p)
            last = p
        else:
            npki = 0.125 * mwi[p] + 0.875 * npki
        thr = npki + 0.25 * (spki - npki)

    # 6) refine to the true R peak on the band-passed ECG (+/- 75 ms)
    half = int(0.075 * fs)
    r = []
    for p in peaks:
        lo, hi = max(0, p - int(0.1 * fs) - half), min(len(x), p + half)
        seg = np.abs(bp[lo:hi])
        if len(seg):
            r.append(lo + int(np.argmax(seg)))
    r = np.unique(np.array(r, dtype=int))
    # drop duplicates closer than the refractory period
    keep = [r[0]] if len(r) else []
    for p in r[1:]:
        if p - keep[-1] >= min_dist:
            keep.append(p)
    r = np.array(keep, dtype=int)
    return (r, dict(bp=bp, mwi=mwi)) if return_stages else r
