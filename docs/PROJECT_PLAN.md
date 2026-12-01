# Project plan (4 weeks, 4 members)

| Week | Goal | Milestone |
|---|---|---|
| 1 | Setup, datasets, filters, Pan-Tompkins, start digitizer on synthetic images | R-peak detection works on MIT-BIH |
| 2 | Finish digitizer, features, baseline classifier, start CNN | Digitized image gives correct HR; baseline F1 recorded |
| 3 | CNN tuning, quantization, TinyML metrics, dashboard with both inputs | End-to-end demo; **feature freeze** |
| 4 | Real CardioNode captures, robustness tests, report, slides, video | Final report + live demo |

## Team
| Member | Role | Work package |
|---|---|---|
| M1 | Signal DSP | WP1 |
| M2 | Image digitization | WP2 |
| M3 | ML / TinyML | WP3 |
| M4 | App, integration, testing, report assembly | WP4 |

## Checklists
**WP1**: [ ] filters [ ] Pan-Tompkins vs MIT-BIH [ ] HRV [ ] SQI [ ] fixed-point filter demo
**WP2**: [ ] grid removal [ ] trace extraction [ ] calibration [ ] validation on ECG-Image-Kit [ ] phone-photo robustness
**WP3**: [ ] dataset prep (patient-wise) [ ] baseline RF/SVM [ ] CNN [ ] int8 quantization [ ] size/RAM/latency report
**WP4**: [ ] upload CSV [ ] upload image [ ] plots [ ] prediction + confidence [ ] quality warning [ ] PDF/report export [ ] disclaimer

## Class scope (locked in Week 1)
Rule-based: normal sinus, bradycardia, tachycardia, irregular. ML: Normal / AF / Other / Noisy. Stretch: N / S / V beats.
