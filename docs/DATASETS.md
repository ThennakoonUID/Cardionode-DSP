# Datasets

| Dataset | Use | Notes |
|---|---|---|
| MIT-BIH Arrhythmia (PhysioNet `mitdb`) | R-peak validation, beat classes | 360 Hz, 48 records, resample to 250 Hz |
| PhysioNet/CinC 2017 | AF / Normal / Other / Noisy classifier | 300 Hz single lead, ~8.5k recordings |
| PTB-XL | Image path, extra diagnoses (stretch) | 12-lead, 500/100 Hz |
| ECG-Image-Kit / PhysioNet 2024 challenge | Synthetic ECG images with ground truth | Validate digitizer |
| Mendeley "ECG Images of Cardiac Patients" | Real scanned reports | Check licence before use |
| Own CardioNode captures | Real-device test set | Record with consent; do not publish personal data |

Check each dataset's licence and citation requirements; cite them in the report. Download with `python scripts/download_data.py <name>`.
