"""ECG image digitization: paper-ECG image -> 1D signal in mV at 250 Hz.

Baseline implementation for clean scans / synthetic images. Extending it to phone photos
(perspective correction, uneven lighting, multi-lead layouts) is the main WP2 work.
Standard paper: 25 mm/s horizontally, 10 mm/mV vertically; 1 small square = 1 mm.
"""
import numpy as np
import cv2

from .. import config as C
from ..preprocessing import resample_to

MM_PER_S = 25.0
MM_PER_MV = 10.0


def remove_grid(img_bgr):
    """Return a binary mask (uint8, 255 = trace) with the coloured grid removed.

    Grid is assumed red/pink/light; the trace is dark (black/dark blue).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    dark = gray < 90                               # dark pixels
    low_sat = hsv[..., 1] < 120                    # not strongly red/pink
    mask = (dark & low_sat).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return mask


def estimate_px_per_mm(img_bgr):
    """Estimate pixels per mm from grid periodicity (autocorrelation of the grid mask).

    Works on clean images with a visible grid. Falls back to None if no clear periodicity;
    then ask the user to enter it (or calibrate from the 1 mV pulse).
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    grid = ((hsv[..., 1] > 40) & (hsv[..., 2] > 120)).astype(float)
    prof = grid.mean(axis=0)
    prof = prof - prof.mean()
    if np.allclose(prof, 0):
        return None
    ac = np.correlate(prof, prof, mode="full")[len(prof) - 1:]
    ac /= ac[0] + 1e-12
    for lag in range(3, len(ac) // 2):
        if ac[lag] > ac[lag - 1] and ac[lag] >= ac[lag + 1] and ac[lag] > 0.3:
            return float(lag)  # first strong periodicity = 1 mm minor grid
    return None


def extract_trace(mask):
    """Column-wise centroid of trace pixels. Returns y (row, float) per column, NaN if missing."""
    h, w = mask.shape
    rows = np.arange(h)[:, None]
    wsum = (mask > 0).sum(axis=0)
    y = np.where(wsum > 0, (rows * (mask > 0)).sum(axis=0) / np.maximum(wsum, 1), np.nan)
    # interpolate small gaps
    idx = np.arange(w)
    good = np.isfinite(y)
    if good.sum() < 2:
        return y
    return np.interp(idx, idx[good], y[good])


def digitize_image(path_or_array, px_per_mm=None, fs_out=C.FS_TARGET, roi=None):
    """Digitize a single-lead strip. Returns (signal_mv, meta dict).

    roi: optional (x0, y0, x1, y1) crop around the lead to digitize.
    """
    img = cv2.imread(str(path_or_array)) if isinstance(path_or_array, (str, bytes)) or hasattr(path_or_array, "__fspath__") \
        else path_or_array
    if img is None:
        raise ValueError("Could not read image")
    if roi is not None:
        x0, y0, x1, y1 = roi
        img = img[y0:y1, x0:x1]
    px = px_per_mm or estimate_px_per_mm(img)
    if px is None:
        raise ValueError("Could not estimate grid size; pass px_per_mm explicitly")
    mask = remove_grid(img)
    y = extract_trace(mask)
    y = np.interp(np.arange(len(y)), np.arange(len(y))[np.isfinite(y)], y[np.isfinite(y)])
    baseline = np.median(y)
    mv = -(y - baseline) / (px * MM_PER_MV)          # image y grows downward
    fs_px = px * MM_PER_S                            # columns per second
    sig = resample_to(mv, fs_px, fs_out)
    return sig, dict(px_per_mm=px, fs_px=fs_px, duration_s=len(mv) / fs_px)
