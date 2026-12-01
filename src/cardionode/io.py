"""Loading ECG data from CSV (device/ADC), or PhysioNet WFDB records."""
import numpy as np

from . import config as C
from .analog_model import counts_to_mv
from .preprocessing import resample_to


def load_csv(path_or_buf, fs_in: float, unit: str = "mv", adc_bits: int = 12, vref: float = 3.3,
             gain: float = C.TOTAL_GAIN):
    """Load a single-column (or last column) CSV. unit: 'mv' | 'v_out' | 'counts'.

    Returns the signal in mV at electrode level, resampled to FS_TARGET.
    """
    arr = np.genfromtxt(path_or_buf, delimiter=",", comments="#")
    x = arr if arr.ndim == 1 else arr[:, -1]
    x = x[np.isfinite(x)]
    if unit == "counts":
        x = counts_to_mv(x, adc_bits, vref, gain)
    elif unit == "v_out":
        x = x / gain * 1e3
    return resample_to(x, fs_in, C.FS_TARGET)


def load_wfdb(record: str, pn_dir: str = None, channel: int = 0):
    """Load a PhysioNet record, returning (signal_mv_at_250Hz, annotation_samples_at_250Hz or None)."""
    import wfdb
    rec = wfdb.rdrecord(record, pn_dir=pn_dir)
    x = rec.p_signal[:, channel]
    fs = rec.fs
    try:
        ann = wfdb.rdann(record, "atr", pn_dir=pn_dir)
        samples = np.round(ann.sample * C.FS_TARGET / fs).astype(int)
    except Exception:
        samples = None
    return resample_to(x, fs, C.FS_TARGET), samples
