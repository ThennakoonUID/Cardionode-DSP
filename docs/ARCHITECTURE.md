# Architecture

```
CSV / ADC capture ──┐
                    ├─► resample 250 Hz ─► notch 50 Hz ─► band-pass ─► (baseline removal)
Image of ECG report ┘        ▲                                              │
  └► digitizer (WP2) ────────┘                                              ▼
                                         Pan-Tompkins R peaks ─► HR / HRV / SQI
                                                                       │
                                  rule engine  ◄──────────────────────┤
                                  TinyML 1D-CNN (int8) ◄───────────────┘
                                                                       ▼
                                                           Streamlit / PWA dashboard
```

## Modules
| Module | Purpose | Owner |
|---|---|---|
| `analog_model.py` | Software model of the CardioNode analog chain + ADC counts to mV | M1 |
| `preprocessing.py` | Resample, notch, band-pass, baseline removal, windowing | M1 |
| `pan_tompkins.py` | QRS detection | M1 |
| `features.py`, `quality.py` | HRV, rule-based rhythm, signal quality | M1 / M3 |
| `digitizer/` | Image to signal | M2 |
| `ml/` | CNN, training, int8 quantization | M3 |
| `app/` | Dashboard | M4 |

## Analog chain assumptions (from the EN2091 report)
Total gain ~730 (IA 110 x HPF 2.575 x LPF 2.575), HPF 0.59 Hz, notch centred at 48.23 Hz (not 50 Hz), LPF 88.42 Hz.
Adjust `config.py` if you change the gain pot.

## Embedded deployment (simulated)
No hardware. Report int8 model size, parameter count, MACs, estimated RAM (largest activation tensor + arena),
latency on desktop and an estimate for ESP32/STM32 from literature or an emulator (Wokwi/Renode).
Also show a fixed-point (Q15) biquad filter implementation vs the float SciPy filter.
