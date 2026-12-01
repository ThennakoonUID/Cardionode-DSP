"""CardioNode DSP dashboard. Run: streamlit run app/streamlit_app.py"""
import io
import numpy as np
import pandas as pd
import streamlit as st

from cardionode import config as C
from cardionode.preprocessing import preprocess
from cardionode.pan_tompkins import pan_tompkins
from cardionode.features import hrv_features, rule_based_rhythm
from cardionode.quality import signal_quality
from cardionode.synthetic import synthetic_ecg
from cardionode.io import load_csv

st.set_page_config(page_title="CardioNode DSP", page_icon="🫀", layout="wide")
st.title("🫀 CardioNode DSP: ECG abnormality screening")
st.warning("Educational screening tool only. Not a medical device. Not for diagnosis.")

src = st.sidebar.radio("Input", ["Demo (synthetic)", "CSV signal", "ECG image"])
signal_mv = None

if src == "Demo (synthetic)":
    hr = st.sidebar.slider("Heart rate (bpm)", 40, 160, 72)
    x, _ = synthetic_ecg(20, hr, noise_mv=0.03, mains_mv=0.1, wander_mv=0.3)
    signal_mv = x
elif src == "CSV signal":
    f = st.sidebar.file_uploader("CSV (one column of samples)", type=["csv", "txt"])
    fs = st.sidebar.number_input("Sampling rate (Hz)", 50, 2000, 250)
    unit = st.sidebar.selectbox("Unit", ["mv", "v_out", "counts"])
    if f:
        signal_mv = load_csv(io.BytesIO(f.read()), fs_in=fs, unit=unit)
        signal_mv = np.asarray(signal_mv)
else:
    from cardionode.digitizer import digitize_image
    import cv2
    f = st.sidebar.file_uploader("ECG image", type=["png", "jpg", "jpeg"])
    px = st.sidebar.number_input("Pixels per mm (0 = auto)", 0.0, 100.0, 0.0)
    if f:
        img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
        st.image(img[..., ::-1], caption="Input image", use_container_width=True)
        try:
            signal_mv, meta = digitize_image(img, px_per_mm=px or None)
            st.caption(f"Digitized {meta['duration_s']:.1f} s at {meta['px_per_mm']:.1f} px/mm")
        except ValueError as e:
            st.error(str(e))

if signal_mv is not None and len(signal_mv) > C.FS_TARGET * 3:
    clean = preprocess(signal_mv, C.FS_TARGET)
    peaks = pan_tompkins(clean)
    t = np.arange(len(clean)) / C.FS_TARGET
    feats = hrv_features(peaks)
    q = signal_quality(clean)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Heart rate", f"{feats['hr_bpm']:.0f} bpm" if np.isfinite(feats["hr_bpm"]) else "n/a")
    c2.metric("SDNN", f"{feats['sdnn_ms']:.0f} ms" if np.isfinite(feats["sdnn_ms"]) else "n/a")
    c3.metric("RMSSD", f"{feats['rmssd_ms']:.0f} ms" if np.isfinite(feats["rmssd_ms"]) else "n/a")
    c4.metric("Signal quality", "OK" if q["acceptable"] else "Poor")

    st.subheader("Rule-based rhythm: " + rule_based_rhythm(feats))
    # TODO (WP3): call the TinyML model here and show class probabilities.

    raw_df = pd.DataFrame({"t": t[: len(signal_mv)], "raw": signal_mv[: len(t)]}).set_index("t")
    st.line_chart(raw_df, height=200)
    df = pd.DataFrame({"t": t, "filtered": clean}).set_index("t")
    st.line_chart(df, height=250)
    st.caption(f"{len(peaks)} R peaks detected")
elif signal_mv is not None:
    st.info("Signal too short (need > 3 s).")
