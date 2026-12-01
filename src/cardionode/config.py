"""Project-wide constants. Every module outputs a NumPy array at FS_TARGET in mV."""

FS_TARGET = 250  # Hz, common sampling rate for the whole pipeline

# --- CardioNode analog front-end (see the EN2091 analog report) ---
TOTAL_GAIN = 730.0       # IA (~110) x HPF (2.575) x LPF (2.575); adjustable by the gain pot
HPF_FC = 0.59            # Hz, 4th order Butterworth (R = 27 kOhm, C = 10 uF)
LPF_FC = 88.42           # Hz, 4th order Butterworth (R = 18 kOhm, C = 100 nF)
NOTCH_FC = 48.23         # Hz, actual notch centre (33 kOhm / 100 nF), two cascaded stages
NOTCH_Q = 8.0            # assumed, tune against the measured frequency response

MAINS_HZ = 50.0

# --- Rhythm thresholds ---
BRADY_BPM = 60
TACHY_BPM = 100
