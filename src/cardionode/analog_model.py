"""Software model of the CardioNode analog chain.

Use it to make public datasets look like the device output (domain-gap mitigation)
and to compare analog-only vs analog + digital filtering.
"""
import numpy as np
from scipy import signal

from . import config as C


def analog_chain_sos(fs: float = C.FS_TARGET, notch_q: float = C.NOTCH_Q):
    """Return a list of SOS sections modelling HPF -> notch (x2) -> LPF."""
    hpf = signal.butter(4, C.HPF_FC, btype="highpass", fs=fs, output="sos")
    lpf = signal.butter(4, C.LPF_FC, btype="lowpass", fs=fs, output="sos")
    b, a = signal.iirnotch(C.NOTCH_FC, notch_q, fs=fs)
    notch = signal.tf2sos(b, a)
    return [hpf, notch, notch, lpf]


def apply_analog_chain(x_mv, fs: float = C.FS_TARGET, gain: float = C.TOTAL_GAIN,
                       notch_q: float = C.NOTCH_Q, apply_gain: bool = False):
    """Filter an ECG (mV at the electrodes) like the analog board would.

    If apply_gain is True the result is the simulated output voltage (mV x gain).
    """
    y = np.asarray(x_mv, dtype=float)
    for sos in analog_chain_sos(fs, notch_q):
        y = signal.sosfilt(sos, y)  # causal, like the real analog chain
    return y * gain if apply_gain else y


def counts_to_mv(counts, adc_bits: int = 12, vref: float = 3.3, gain: float = C.TOTAL_GAIN,
                 offset_v: float = None):
    """Convert raw ADC counts back to the electrode-level ECG in mV.

    The analog output swings around 0 V, so a real ADC needs a DC offset (default Vref/2).
    """
    offset_v = vref / 2 if offset_v is None else offset_v
    volts = np.asarray(counts, dtype=float) / (2 ** adc_bits - 1) * vref - offset_v
    return volts / gain * 1e3
