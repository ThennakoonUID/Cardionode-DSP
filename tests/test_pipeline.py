import numpy as np
import cv2

from cardionode.synthetic import synthetic_ecg
from cardionode.preprocessing import preprocess, resample_to, notch
from cardionode.pan_tompkins import pan_tompkins
from cardionode.features import hrv_features, rule_based_rhythm
from cardionode.analog_model import apply_analog_chain, counts_to_mv
from cardionode.digitizer import digitize_image
from cardionode import config as C

FS = C.FS_TARGET


def _match(det, truth, tol=int(0.05 * FS)):
    tp = sum(np.any(np.abs(det - t) <= tol) for t in truth)
    return tp / len(truth), tp / max(len(det), 1)


def test_pan_tompkins_clean_and_noisy():
    x, r = synthetic_ecg(30, 75, noise_mv=0.05, mains_mv=0.15, wander_mv=0.4)
    y = preprocess(x, FS, baseline=False)
    sens, prec = _match(pan_tompkins(y), r)
    assert sens > 0.98 and prec > 0.98


def test_heart_rate_and_rules():
    for hr, label in [(45, "bradycardia"), (72, "normal sinus rhythm"), (130, "tachycardia")]:
        x, _ = synthetic_ecg(30, hr)
        f = hrv_features(pan_tompkins(preprocess(x, FS)))
        assert abs(f["hr_bpm"] - hr) < 3
        assert rule_based_rhythm(f) == label


def test_resample_length():
    x = np.random.randn(360 * 10)
    assert abs(len(resample_to(x, 360, 250)) - 2500) <= 1


def test_digital_notch_removes_mains():
    t = np.arange(0, 10, 1 / FS)
    y = notch(np.sin(2 * np.pi * 50 * t))
    assert np.std(y[FS:-FS]) < 0.05


def test_analog_model_attenuates_mains_and_dc():
    t = np.arange(0, 20, 1 / FS)
    ac = np.sin(2 * np.pi * 10 * t)
    assert np.std(apply_analog_chain(ac)[5 * FS:]) > 0.6
    assert np.std(apply_analog_chain(np.sin(2 * np.pi * 48.23 * t))[5 * FS:]) < 0.1


def test_counts_to_mv_zero_signal():
    assert abs(counts_to_mv(np.array([2047.5]))[0]) < 1e-6


def test_image_digitizer_recovers_hr():
    # render a synthetic paper ECG: 25 mm/s, 10 mm/mV, 8 px/mm
    px = 8
    x, r = synthetic_ecg(8, 80, noise_mv=0.0)
    w, h = int(8 * 25 * px), 400
    img = np.full((h, w, 3), 255, np.uint8)
    for i in range(0, w, px):
        img[:, i] = (200, 200, 255) if (i // px) % 5 else (150, 150, 255)  # BGR pink/red grid
    for j in range(0, h, px):
        img[j, :] = (200, 200, 255) if (j // px) % 5 else (150, 150, 255)
    cols = np.arange(w)
    ys = h // 2 - np.interp(cols / (25 * px), np.arange(len(x)) / FS, x) * 10 * px
    pts = np.stack([cols, ys], 1).astype(np.int32)
    cv2.polylines(img, [pts], False, (0, 0, 0), 2)
    sig, meta = digitize_image(img, px_per_mm=px)
    f = hrv_features(pan_tompkins(preprocess(sig, FS)))
    assert abs(f["hr_bpm"] - 80) < 4
