import tempfile
import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import parselmouth
import streamlit as st
from parselmouth.praat import call

import base64
from pathlib import Path

# --- Utility Functions ---

def add_bg_video(video_path: str):
    """Adds a looping, muted, full-screen background video."""
    video_file = Path(video_path)
    if not video_file.exists():
        # Fallback to a solid color or default Streamlit background if video is missing
        st.warning(f"Background video not found: {video_path}. Using a dark background.")
        return

    video_bytes = video_file.read_bytes()
    encoded = base64.b64encode(video_bytes).decode()

    video_html = f"""
    <video autoplay muted loop playsinline
           style="
               position: fixed;
               right: 0;
               bottom: 0;
               min-width: 100%;
               min-height: 100%;
               width: auto;
               height: auto;
               z-index: -100; /* Lower z-index to be behind content */
               object-fit: cover;
               filter: brightness(0.65) blur(2px); /* Darken and slightly blur the background */
           ">
        <source src="data:video/mp4;base64,{encoded}" type="video/mp4">
        Your browser does not support the video tag.
    </video>
    """
    st.markdown(video_html, unsafe_allow_html=True)

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(page_title="Parkinson's Voice Screening | AI-Powered Biomarker Analysis", layout="wide")

# --- CUSTOM CSS & STYLING ---
# Implementing a modern dark theme with custom fonts, gradients, and subtle animations.
st.markdown(
    """
    <style>
    /* Import a clean, modern font */
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;700&display=swap');

    html, body {
        font-family: 'Roboto', sans-serif !important;
        color: #E0E0E0; /* Light gray text for dark background */
        background-color: transparent; /* Allows the video/fallback to show */
    }

    /* Main Streamlit container adjustments */
    .stApp {
        background-color: rgba(0, 0, 0, 0.4); /* Subtle transparent overlay on video */
        padding-top: 50px;
    }

    /* Header Styling */
    .header-container {
        padding: 30px;
        background: rgba(18, 18, 18, 0.7); /* Dark semi-transparent background */
        border-radius: 15px;
        margin-bottom: 40px;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.5);
        text-align: center;
    }
    .header-title {
        font-size: 3.5em;
        font-weight: 700;
        margin-bottom: 0px;
        /* Dynamic gradient text */
        background: linear-gradient(90deg, #0077B6, #00B4D8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        color: #00B4D8; /* Fallback color */
    }
    .header-subtitle {
        font-size: 1.2em;
        color: #90E0EF;
        font-weight: 300;
        margin-top: 5px;
    }
    .logo-icon {
        font-size: 2.5em;
        color: #ADE8F4;
        margin-right: 15px;
    }

    /* Information Card Styling */
    .info-card {
        background-color: rgba(30, 30, 30, 0.85); /* Darker, slightly transparent card */
        border-radius: 12px;
        padding: 20px;
        text-align: left;
        backdrop-filter: blur(5px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
        font-size: 15px;
        transition: transform 0.3s ease-in-out;
        min-height: 180px; /* Ensure consistent height */
        border-left: 5px solid #00B4D8; /* Accent line */
    }
    .info-card:hover {
        transform: translateY(-5px); /* Subtle lift on hover */
        box-shadow: 0 10px 20px rgba(0, 0, 0, 0.5);
    }
    .info-card strong {
        color: #90E0EF;
        font-size: 1.1em;
        display: block;
        margin-bottom: 10px;
    }
    
    /* Result Box Styling */
    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(255, 255, 255, 0.4); }
        70% { box-shadow: 0 0 0 20px rgba(255, 255, 255, 0); }
        100% { box-shadow: 0 0 0 0 rgba(255, 255, 255, 0); }
    }

    .stage-box {
        padding: 30px;
        border-radius: 20px;
        font-size: 2.2em;
        text-align: center;
        font-weight: bold;
        margin-top: 25px;
        color: white;
        transition: all 0.5s ease;
        border: 2px solid white;
        animation: pulse 1.5s infinite; /* Adding the pulse animation */
    }
    .stage-box .confidence {
        font-size: 0.6em;
        font-weight: 400;
        opacity: 0.9;
        display: block;
        margin-top: 10px;
    }

    /* Button Styling (for a modern gradient look) */
    div.stButton > button {
        background-image: linear-gradient(45deg, #0077B6, #00B4D8, #48CAE4);
        color: white !important;
        border: none;
        border-radius: 8px;
        padding: 10px 25px;
        font-size: 1.1em;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0, 180, 216, 0.4);
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 180, 216, 0.6);
        background-image: linear-gradient(45deg, #00B4D8, #48CAE4, #90E0EF);
    }
    
    /* Custom divider */
    .divider {
        height: 2px;
        background: linear-gradient(90deg, rgba(0, 180, 216, 0.1), #00B4D8, rgba(0, 180, 216, 0.1));
        margin: 40px 0;
    }

    .footer {
        margin-top: 70px;
        padding: 20px 0;
        text-align: center;
        font-size: 14px;
        color: #777777;
        border-top: 1px solid rgba(255, 255, 255, 0.1);
    }

    /* Data Table Styling for Extracted Features */
    .st-emotion-cache-121p001 table { /* Target Streamlit DataFrame */
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid #00B4D8;
    }
    .st-emotion-cache-121p001 thead tr th {
        background-color: #0077B6 !important;
        color: white !important;
    }
    .st-emotion-cache-121p001 tbody tr:nth-child(odd) {
        background-color: rgba(30, 30, 30, 0.8) !important;
    }
    .st-emotion-cache-121p001 tbody tr:nth-child(even) {
        background-color: rgba(40, 40, 40, 0.8) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------------------------------------
# LOAD MODEL & TRAINING STATS
# (Keep this section the same as it's the core logic)
# -------------------------------------------------
@st.cache_resource
def load_assets():
    """Load model, scaler, and dataset statistics."""
    # NOTE: Assuming you have 'xgb_stage_model.pkl', 'scaler.pkl', and 'parkinsons.csv'
    try:
        model = joblib.load("xgb_stage_model.pkl")
        scaler = joblib.load("scaler.pkl")
        df = pd.read_csv("parkinsons.csv")
    except FileNotFoundError as e:
        st.error(f"Error loading required files: {e}. Please ensure 'xgb_stage_model.pkl', 'scaler.pkl', and 'parkinsons.csv' are in the same directory.")
        st.stop()


    # Derive stage if not present (as in your original code)
    if "stage" not in df.columns:
        df["stage"] = 0
        df.loc[(df["status"] == 1) & (df["PPE"] < 0.20), "stage"] = 1
        df.loc[(df["status"] == 1) & (df["PPE"] >= 0.20), "stage"] = 2

    features = df.drop(columns=["name", "status", "stage"]).columns.tolist()
    mean_row = df[features].mean()

    return model, scaler, features, mean_row

# Add the background video call right after the styling
add_bg_video("bg.mp4")

model, scaler, feature_cols, feature_means = load_assets()

# Mapping for results
stage_labels = {
    0: ("Stage 0 – Healthy", "#23CE6B"),       # Green
    1: ("Stage 1 – Mild Parkinson's Disease", "#F79F1F"), # Orange
    2: ("Stage 2 – Severe Parkinson's Disease", "#EA2027"),# Red
}


# -------------------------------------------------
# AUDIO FEATURE EXTRACTION FUNCTION
# (Keep this section the same)
# -------------------------------------------------
def extract_features(uploaded_file):
    """Extract acoustic features from uploaded wav file."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    sound = parselmouth.Sound(tmp_path)

    # Pitch-based features
    pitch = sound.to_pitch()
    freq = pitch.selected_array["frequency"]
    freq = freq[freq > 0]
    fo = float(np.mean(freq)) if len(freq) else 0
    fhi = float(np.max(freq)) if len(freq) else 0
    flo = float(np.min(freq)) if len(freq) else 0

    # Jitter and Shimmer
    pp = call(sound, "To PointProcess (periodic, cc)", 75, 500)
    jitter = call(pp, "Get jitter (local)", 0, 0, 75, 500, 1.3) * 100
    shimmer = call([sound, pp], "Get shimmer (local)", 0, 0, 75, 500, 1.3, 1.6)

    # Harmonics-to-noise ratio (HNR)
    harm = call(sound, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
    vals = harm.values[harm.values != -200]
    hnr = float(np.mean(vals)) if len(vals) > 0 else 0

    # PPE (Pitch Period Entropy)
    ppe = float(np.std(np.log(freq))) if len(freq) > 0 else 0

    # Audio waveform
    y, sr = librosa.load(tmp_path, sr=None)

    feature_row = feature_means.copy()
    update = {
        "MDVP:Fo(Hz)": fo,
        "MDVP:Fhi(Hz)": fhi,
        "MDVP:Flo(Hz)": flo,
        "MDVP:Jitter(%)": jitter,
        "MDVP:Shimmer": shimmer,
        "HNR": hnr,
        "PPE": ppe,
        "NHR": max(0, 1 - (hnr / 40)), # Crude NHR calculation for demo consistency
    }
    for key, value in update.items():
        if key in feature_row.index:
            feature_row[key] = value

    features_df = pd.DataFrame([feature_row.values], columns=feature_row.index)
    return features_df, y, sr

# -------------------------------------------------
# PREDICTION FUNCTION
# (Keep this section the same)
# -------------------------------------------------
def predict_stage(features):
    """Predict Parkinson's stage and confidence from features."""
    scaled = scaler.transform(features[feature_cols])
    probs = model.predict_proba(scaled)[0]
    stage = int(np.argmax(probs))
    confidence = float(np.max(probs)) * 100
    return stage, confidence


# =================================================
#                         UI
# =================================================

# 1. Header (Replaced by fancy CSS version)
st.markdown(
    f"""
    <div class='header-container'>
        <p class='header-title'><span class='logo-icon'>🧠</span> Parkinson's VoiceScreen</p>
        <p class='header-subtitle'>AI-Powered Speech Biomarker Analysis for Early PD Stage Detection</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# 2. Upload & Analysis Section
main_container = st.container()
with main_container:
    col_l, col_center, col_r = st.columns([1, 2, 1])

    with col_center:
        st.subheader("Upload Audio for Analysis")
        file = st.file_uploader(
            "🎤 Please upload a clear .wav speech recording of the sustained 'Aah' sound.",
            type=["wav"],
        )
        
        # Audio playback and analysis logic
        if file:
            st.audio(file, format="audio/wav")
            
            # Using a custom button look from the CSS
            if st.button("🔍 Analyze Voice"):
                with st.spinner("Extracting acoustic biomarkers and classifying stage..."):
                    df_feat, y, sr = extract_features(file)
                    stage, conf = predict_stage(df_feat)

                label, color = stage_labels[stage]
                
                # Custom result box with animation
                st.markdown(
                    f"""
                    <div class='stage-box' style='background-color:{color}; border-color:{color};'>
                        <span style="font-size: 1.2em;">CLASSIFICATION RESULT</span><br>
                        {label}
                        <span class='confidence'>{conf:.2f}% Confidence Score</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # 3. Visual & Data Insights (Grid Layout)
                st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
                st.subheader("Detailed Analysis & Visual Insights")

                viz_col, data_col = st.columns([2, 1])

                with viz_col:
                    st.markdown("#### 📉 Speech Waveform")
                    # Waveform plot
                    fig, ax = plt.subplots(figsize=(9, 3))
                    librosa.display.waveshow(y, sr=sr, ax=ax, color="#00E7FF")
                    ax.set_title(None) # Remove default matplotlib title
                    ax.tick_params(colors='white')
                    ax.spines['left'].set_color('white')
                    ax.spines['bottom'].set_color('white')
                    ax.set_facecolor('none')
                    fig.patch.set_alpha(0) # Make figure background transparent
                    st.pyplot(fig)
                    # Trigger the diagram of the voice analysis (optional, adds technical depth)
                    # 

                with data_col:
                    st.markdown("#### 🔬 Extracted Biomarkers")
                    # Display the extracted features for technical users
                    display_feat = df_feat.T.rename(columns={0: "Value"})
                    st.dataframe(display_feat, use_container_width=True)


# 4. Educational Content (Card Grid)
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown("## 🧠 Understanding Parkinson's Disease and Voice Biomarkers")

info_col1, info_col2, info_col3, info_col4 = st.columns(4)

info_col1.markdown(
    """
    <div class='info-card'>
    <strong>The Condition: Parkinson's Disease</strong><br>
    PD is a progressive nervous system disorder primarily affecting movement. It is caused by the loss of dopamine-producing neurons in the substantia nigra region of the brain.
    </div>
    """,
    unsafe_allow_html=True,
)

info_col2.markdown(
    """
    <div class='info-card'>
    <strong>Key Motor Symptoms</strong><br>
    The classic triad includes **Tremor** (involuntary shaking), **Rigidity** (stiffness), and **Bradykinesia** (slowness of movement). These affect daily tasks and quality of life.
    </div>
    """,
    unsafe_allow_html=True,
)

info_col3.markdown(
    """
    <div class='info-card'>
    <strong>Voice as a Biomarker (Dysphonia)</strong><br>
    Changes in speech, known as hypokinetic dysphonia, are often one of the earliest signs. This includes a quiet, breathy voice (Hypophonia), monotonic pitch, and vocal instability (Jitter/Shimmer).
    </div>
    """,
    unsafe_allow_html=True,
)

info_col4.markdown(
    """
    <div class='info-card'>
    <strong>Acoustic Features Explained</strong><br>
    **Jitter/Shimmer:** Measures of pitch/amplitude variation (instability). **HNR/NHR:** Relate to the ratio of harmonic energy vs. noisy components in the voice, reflecting vocal fold health.
    </div>
    """,
    unsafe_allow_html=True,
)


# 5. Footer
st.markdown(
    """
    <div class='footer'>
    <p>⚠️ **Disclaimer:** This application is an academic research prototype and demonstration. It is **NOT** a clinical diagnostic tool. Always consult a qualified medical professional for diagnosis and treatment.</p>
    <p>© 2025 Parkinson's Voice Screening System | Built with Python, Streamlit, and XGBoost.</p>
    </div>
    """,
    unsafe_allow_html=True,
)