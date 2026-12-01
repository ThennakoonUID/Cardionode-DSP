# CardioNode DSP 🫀

**DSP + TinyML ECG abnormality screening** , the software extension of the [CardioNode](#about-the-analog-front-end) analog ECG monitor
(EN2091 Analog Design Project, Dept. of Electronic & Telecommunication Engineering, University of Moratuwa).

> ⚠️ **Educational use only.** This is not a medical device and must not be used for diagnosis, treatment or life support.

The analog board delivers a clean, band-limited ECG (0.5 to 88 Hz, 50 Hz notched). This project adds the digital half:
a DSP pipeline, a small int8 neural network for basic rhythm screening, an **ECG-image digitizer** for paper reports,
and a **dashboard** that shows everything.

## Features
- **Two inputs, one pipeline:** CSV/ADC capture *or* photo/scan of an ECG report → 1-D signal @ 250 Hz in mV
- **DSP:** resampling, digital 50 Hz notch, band-pass, baseline removal, Pan-Tompkins R-peak detection (from scratch)
- **Analog-chain model:** simulate the CardioNode HPF / notch / LPF in software; convert ADC counts back to mV
- **Features:** heart rate, SDNN, RMSSD, pNN50, signal-quality index
- **Screening:** rule-based (normal / brady / tachy / irregular) + TinyML 1D-CNN (Normal / AF / Other / Noisy)
- **TinyML:** int8 TFLite model, size / accuracy / latency / RAM report
- **Dashboard:** Streamlit app (upload CSV or image, plots, R peaks, HR, quality warning)

## Pipeline
```
CSV / ADC ──┐
            ├─► resample 250 Hz ─► notch ─► band-pass ─► R-peaks ─► HR/HRV/SQI ─► rules + TinyML ─► dashboard
ECG image ──┘ (digitizer)
```
Interface contract: every module returns a 1-D NumPy array at **250 Hz in mV**. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start
```bash
git clone https://github.com/<your-org>/cardionode-dsp.git
cd cardionode-dsp
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest -q                                              # all tests should pass
streamlit run app/streamlit_app.py                     # opens the dashboard (try "Demo (synthetic)")
```
For the ML part: `pip install -r requirements-ml.txt`.

## Usage
```python
from cardionode.synthetic import synthetic_ecg
from cardionode.preprocessing import preprocess
from cardionode.pan_tompkins import pan_tompkins
from cardionode.features import hrv_features, rule_based_rhythm

x, _ = synthetic_ecg(30, hr_bpm=72, mains_mv=0.1, wander_mv=0.3)
clean = preprocess(x, fs_in=250)
peaks = pan_tompkins(clean)
f = hrv_features(peaks)
print(f["hr_bpm"], rule_based_rhythm(f))
```
Digitize an image: `from cardionode.digitizer import digitize_image; sig, meta = digitize_image("report.png", px_per_mm=8)`

Load a CardioNode capture: `from cardionode.io import load_csv; x = load_csv("capture.csv", fs_in=1000, unit="counts")`
(set `adc_bits`, `vref`, and `gain` to match your ADC and gain-pot setting).

## Data and training
```bash
python scripts/download_data.py mitbih        # R-peak validation
python scripts/download_data.py cinc2017      # classifier (large)
python -m cardionode.ml.train --data data/processed/cinc2017.npz --epochs 30
python -m cardionode.ml.quantize --model models/cnn_float.keras --calib models/test_split.npz
```
Details and licences: [docs/DATASETS.md](docs/DATASETS.md). Always **split by patient**.

## Repository layout
```
src/cardionode/      core library (analog_model, preprocessing, pan_tompkins, features, quality, io, synthetic)
src/cardionode/digitizer/   ECG image → signal
src/cardionode/ml/   CNN, training, int8 quantization
app/                 Streamlit dashboard
tests/               pytest unit tests (synthetic ECG + synthetic paper image)
notebooks/           experiments (see notebooks/README.md)
scripts/             dataset download helpers
docs/                architecture, plan, datasets
reports/             figures and experiment log
models/              trained models (.tflite tracked, large files ignored)
```

## Status
| Component | State |
|---|---|
| Filters, analog-chain model, Pan-Tompkins, HRV, rules, SQI | ✅ working, tested on synthetic data |
| Image digitizer | 🟡 baseline for clean images; needs real-image robustness |
| CNN training + int8 quantization | 🟡 scaffold, needs data prep for CinC 2017 |
| Dashboard | 🟡 signal + image input working; ML hook is a TODO |
| Validation on MIT-BIH / CinC / ECG-Image-Kit | ⬜ to do |

## Results (fill in)
| Metric | Value |
|---|---|
| R-peak sensitivity / precision (MIT-BIH, ±50 ms) | |
| Mains residual: analog-only vs analog+digital (dB) | |
| Classifier macro-F1 (patient-wise split) | |
| int8 vs float accuracy drop | |
| Model size / params / latency | |
| Digitizer HR error / RMSE / correlation | |

## About the analog front-end
Three-electrode battery-powered ECG: TL074 instrumentation amplifier (gain ≈ 110, adjustable), Right Leg Drive, 4th-order Butterworth HPF (0.59 Hz),
dual-stage 50 Hz notch (actual centre 48.23 Hz), 4th-order Butterworth LPF (88.4 Hz), total gain ≈ 730, ±5 V supply.
The software notch in this repo compensates the 48.23 Hz offset.

## Cardionode-DSP Team

* [Induwara Thennakoon](https://github.com)
* [Member 2 Name](https://github.com)
* [Member 3 Name](https://github.com)
* [Member 4 Name](https://github.com)
## License
MIT, see [LICENSE](LICENSE). Datasets keep their own licences.

## Acknowledgements
PhysioNet (MIT-BIH, CinC 2017, PTB-XL, ECG-Image-Kit), Pan & Tompkins (1985), University of Moratuwa ENTC.
