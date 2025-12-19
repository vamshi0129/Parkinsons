import streamlit as st
import librosa
import numpy as np
import joblib
import tempfile
import parselmouth
from parselmouth.praat import call
import pandas as pd
import soundfile as sf   # <-- ADDED (backend only)
import os
import base64
from pathlib import Path
# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="Parkinson's Detector",
    layout="wide"
)
# ==================================================
# BACKGROUND IMAGE
# ==================================================
def add_bg_image(image_path: str):
    image_file = Path(image_path)
    if not image_file.exists():
        return

    image_bytes = image_file.read_bytes()
    encoded = base64.b64encode(image_bytes).decode()

    st.markdown(
        f"""
        <style>
        html, body, [data-testid="stAppViewContainer"] {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

add_bg_image("bg1.png")


# ==================================================
# LOAD MODEL & SCALER
# ==================================================
@st.cache_resource
def load_assets():
    model = joblib.load("xgb_binary_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_assets()

# ==================================================
# FEATURE EXTRACTION (BACKEND FIX ONLY)
# ========================================  ==========
def extract_features(audio_file):
    # Load ANY audio format safely
    y, sr = librosa.load(audio_file, sr=None)

    # Save as WAV for Praat
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        sf.write(tmp.name, y, sr)
        tmp_path = tmp.name

    sound = parselmouth.Sound(tmp_path)

    # ---------------- Pitch ----------------
    pitch = sound.to_pitch()
    freq = pitch.selected_array["frequency"]
    freq = freq[freq > 0]

    fo = np.mean(freq) if len(freq) else 0
    fhi = np.max(freq) if len(freq) else 0
    flo = np.min(freq) if len(freq) else 0

    # ---------------- Jitter ----------------
    pp = call(sound, "To PointProcess (periodic, cc)", 75, 500)

    jitter_local = call(pp, "Get jitter (local)", 0, 0, 75, 500, 1.3)
    jitter_abs = call(pp, "Get jitter (local, absolute)", 0, 0, 75, 500, 1.3)
    rap = call(pp, "Get jitter (rap)", 0, 0, 75, 500, 1.3)
    ppq = call(pp, "Get jitter (ppq5)", 0, 0, 75, 500, 1.3)
    ddp = call(pp, "Get jitter (ddp)", 0, 0, 75, 500, 1.3)

    # ---------------- Shimmer ----------------
    shimmer_local = call([sound, pp], "Get shimmer (local)", 0, 0, 75, 500, 1.3, 1.6)
    shimmer_db = call([sound, pp], "Get shimmer (local_dB)", 0, 0, 75, 500, 1.3, 1.6)
    apq3 = call([sound, pp], "Get shimmer (apq3)", 0, 0, 75, 500, 1.3, 1.6)
    apq5 = call([sound, pp], "Get shimmer (apq5)", 0, 0, 75, 500, 1.3, 1.6)
    dda = call([sound, pp], "Get shimmer (dda)", 0, 0, 75, 500, 1.3, 1.6)

    apq = (apq3 + apq5) / 2 if (apq3 and apq5) else 0

    # ---------------- Harmonicity ----------------
    try:
        harmonicity = call(sound, "To Harmonicity (cc)", 0.01, 75, 500, 1.0)
        hnr = call(harmonicity, "Get mean", 0, 0)
        hnr = max(hnr, 0)  # avoid negatives
    except:
        hnr = 0

    nhr = 1 / hnr if hnr > 0 else 0


    # ---------------- Nonlinear ----------------
    rpde = np.std(freq) if len(freq) else 0
    dfa = np.var(freq) if len(freq) else 0
    spread1 = np.log(np.std(freq)) if len(freq) else 0
    spread2 = np.log(np.var(freq)) if len(freq) else 0
    d2 = np.mean(np.diff(freq)) if len(freq) > 1 else 0
    ppe = np.std(np.log(freq)) if len(freq) else 0

    features = np.array([
        fo, fhi, flo,
        jitter_local, jitter_abs, rap, ppq, ddp,
        shimmer_local, shimmer_db, apq3, apq5, apq, dda,
        nhr, hnr,
        rpde, dfa, spread1, spread2, d2, ppe
    ])

    return features.reshape(1, -1)

# ==================================================
# GLOBAL STYLES (UNCHANGED)
# ==================================================
st.markdown("""
<style>
header, footer { visibility: hidden; }
[data-testid="stSidebar"], [data-testid="stSidebarNav"] { display: none; }


.block-container {
    background: transparent;
    padding: 2rem;
}

/* Navbar */
.navbar {
    background-color: #fffff;
    padding: 16px 60px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.brand {
    font-size: 20px;
    font-weight: 700;
    color: white;
}

/* Upload box */
.upload-box {
    max-width: 720px;
    margin: auto;
    padding: 40px;
    border-radius: 16px;
    border: 2px dashed #99f6e4;
    background: white;
    text-align: center;
}
/* Navbar buttons */
.stButton > button {
    background: transparent;
    border: none;
    color: black;
    font-size: 16px;
    font-weight: 500;
    padding: 8px 14px;
    border-radius: 8px;
    cursor: pointer;
}

.stButton > button:hover {
    background-color: transparent;
    color: black;
    box-shadow: 0 4px 15px rgba(0,0,0,0.08);
}

.stButton > button:focus {
    outline: none;
    box-shadow: none;
}

/* Title */
.page-title {
    text-align: center;
    font-size: 40px;
    font-weight: 700;
    margin: 24px 0 6px 0;
}

.page-subtitle {
    text-align: center;
    color: black;
    margin-bottom: 32px;
}

/* Upload box */
.upload-box {
    max-width: 720px;
    margin: auto;
    padding: 40px;
    border-radius: 16px;
    border: 2px dashed #99f6e4;
    background: #f9ffff;
    text-align: center;
}

.upload-box h2,
.upload-box p {
    color: black;
}

.upload-icon {
    font-size: 40px;
    color: #0f766e;
    margin-bottom: 10px;
}

/* File uploader */
div[data-testid="stFileUploader"] {
    background-color: white !important;
    border: 2px dashed #99f6e4;
    border-radius: 16px;
    padding: 16px;
    max-width: 720px;
    margin: 16px auto 0 auto;
}

div[data-testid="stFileUploader"] * {
    background-color : white;
    color: black;
}

div[data-testid="stFileUploader"] button {
    background-color: white;
    color: black !important;
    border-radius: 8px;
}

div[data-testid="stFileUploader"] button:hover {
    background-color: grey;
}

/* How it works */
.section-title {
    text-align: center;
    font-size: 32px;
    font-weight: 600;
    margin: 48px 0 6px 0;
}

.section-subtitle {
    text-align: center;
    color: black;
    margin-bottom: 32px;
}

/* Step cards */
.step-card {
    background: white;
    padding: 28px;
    border-radius: 16px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.09);
    text-align: center;
    color: black;
}

.step-num {
    font-size: 34px;
    color: #99f6e4;
    font-weight: 700;
    margin-bottom: 6px;
}

/* Footer */
.footer {
    margin-top: 40px;
    padding: 20px 60px;
    display: flex;
    justify-content: space-between;
    color: black;
    border-top: 1px solid #eee;
}
            


</style>
""", unsafe_allow_html=True)

# ==================================================
# NAVBAR
# ==================================================
nav_col1, nav_col2, nav_col3 = st.columns([6, 1, 1])

with nav_col1:
    st.markdown("<div class='brand'>Parkinson's Detector</div>", unsafe_allow_html=True)

with nav_col2:
    if st.button("Home"):
        st.switch_page("app.py")

with nav_col3:
    if st.button("About Parkinson's"):
        st.switch_page("pages/about.py")

# ==================================================
# TITLE
# ==================================================
st.markdown("""
<div class="page-title">Parkinson's Disease Detection</div>
<div class="page-subtitle">
AI-powered voice analysis for early Parkinson’s disease detection
</div>
""", unsafe_allow_html=True)

# ==================================================
# UPLOAD SECTION (ONLY LOGIC ADDED)
# ==================================================
st.markdown("""
<div class="upload-box">
    <div class="upload-icon">⬆️</div>
    <h2>Upload Voice Recording</h2>
    <p>Drag and drop your audio file here, or click to browse</p>
</div>
""", unsafe_allow_html=True)

audio_file = st.file_uploader(
    "",
    type=["wav", "mp3", "ogg", "webm"],
    label_visibility="collapsed"
)

if audio_file is not None:
    features = extract_features(audio_file)
    features_scaled = scaler.transform(features)
    prob_pd = model.predict_proba(features_scaled)[0][1]

    # Severity interpretation
    if prob_pd < 0.30:
        severity = "Healthy"
        color = "green"
    elif prob_pd < 0.60:
        severity = "Stage 1 - Mild Risk"
        color = "orange"
    elif prob_pd < 0.80:
        severity = "Stage 2 - Moderate Risk"
        color = "red"
    else:
        severity = "Stage 3 - High Risk"
        color = "darkred"

    st.markdown(f"""
    <div style="
        text-align: center;
        color : black:
        background: rgba(244, 251, 251, 0.85);
        padding: 24px;
        border-radius: 16px;
        box-shadow: 0 8px 25px rgba(0,0,0,0.08);
        max-width: 500px;
        margin: 20px auto;
    ">

    ### Parkinson’s Risk Assessment

    **Detection Confidence:** `{prob_pd*100:.1f}%`  

    **Severity Level:** 
    <span style="color:{color}; font-weight: bold;">{severity}</span>

    </div>
    """, unsafe_allow_html=True)


# ==================================================
# HOW IT WORKS
# ==================================================
st.markdown("""
<div class="section-title">How It Works</div>
<div class="section-subtitle">
Our system uses advanced machine learning to analyze voice patterns
</div>
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)

def step_card(num, title, desc):
    st.markdown(f"""
    <div class="step-card">
        <div class="step-num">{num}</div>
        <h4>{title}</h4>
        <p style="color:#444;">{desc}</p>
    </div>
    """, unsafe_allow_html=True)

with c1:
    step_card("01", "Upload Audio", "Upload or record a voice sample")

with c2:
    step_card("02", "AI Analysis", "XGBoost analyzes tremors and pitch")

with c3:
    step_card("03", "Get Results", "Instant Parkinson’s classification")

# ==================================================
# FOOTER
# ==================================================
st.markdown("""
<div class="footer">
    <span>Parkinson's Disease Detection System</span>
</div>
""", unsafe_allow_html=True)
