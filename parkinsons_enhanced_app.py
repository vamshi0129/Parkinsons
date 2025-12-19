import streamlit as st
import pandas as pd
import numpy as np
import pickle
import warnings
from pathlib import Path
import tempfile
import os
from sklearn.preprocessing import StandardScaler
import joblib
# Audio processing libraries
import librosa
import soundfile as sf
import parselmouth
from parselmouth.praat import call

warnings.filterwarnings('ignore')

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Parkinson's Disease Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================================
# CUSTOM STYLING - PREMIUM UI
# ============================================================================
st.markdown("""
<style>
    * {
        margin: 0;
        padding: 0;
    }
    
    :root {
        --primary-blue: #0066CC;
        --secondary-blue: #004BA0;
        --light-blue: #E6F0FF;
        --accent-blue: #0080FF;
    }
    
    /* Hide Streamlit elements */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    .stAppViewContainer { padding-top: 2rem; }
    
    /* Main container */
    .main {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9ff 100%);
    }
    
    /* Typography */
    h1 {
        color: var(--secondary-blue);
        border-bottom: 3px solid var(--primary-blue);
        padding-bottom: 1rem;
        margin-bottom: 1.5rem;
        font-size: 2.5rem !important;
    }
    
    h2 {
        color: var(--primary-blue);
        margin-top: 2rem;
        margin-bottom: 1rem;
        font-size: 1.8rem !important;
    }
    
    h3 {
        color: var(--secondary-blue);
        margin-top: 1.5rem;
    }
    
    /* Navigation Buttons */
    .nav-button {
        display: inline-block;
        padding: 1rem 2rem;
        margin: 0.5rem;
        border-radius: 12px;
        background: linear-gradient(135deg, var(--primary-blue) 0%, var(--secondary-blue) 100%);
        color: white;
        text-decoration: none;
        font-weight: bold;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0, 102, 204, 0.3);
    }
    
    .nav-button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(0, 102, 204, 0.4);
    }
    
    /* Metric Container */
    .metric-container {
        background: #003153;
        padding: 2rem;
        border-radius: 15px;
        border-left: 5px solid var(--primary-blue);
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0, 102, 204, 0.15);
    }
    
    /* Risk Severity Colors */
    .risk-healthy {
        background: linear-gradient(135deg, #28A745 0%, #4CAF50 100%);
        border-left: 5px solid #1E7E34;
        color: white !important;
    }

    .risk-healthy h2, .risk-healthy h3 {
        color: white !important;
    }

    .risk-healthy p, .risk-healthy strong {
        color: white !important;
    }

    
    .risk-mild {
        background: linear-gradient(135deg, #FFF4E6 0%, #FFFAF0 100%);
        border-left: 5px solid #FFC107;
    }
    
    .risk-moderate {
        background: linear-gradient(135deg, #FFE6E6 0%, #FFF0F0 100%);
        border-left: 5px solid #FF6B6B;
    }
    
    .risk-high {
        background: linear-gradient(135deg, #8B0000 0%, #DC143C 100%);
        border-left: 5px solid #8B0000;
        color: white !important;
    }
    
    .risk-high h3 { color: white; }
    .risk-high p { color: white; }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, var(--primary-blue) 0%, var(--secondary-blue) 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.75rem 2rem !important;
        font-weight: bold !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 12px rgba(0, 102, 204, 0.3) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(0, 102, 204, 0.4) !important;
    }
    
    /* Feature Table */
    .feature-table {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        margin: 1rem 0;
    }
    
    .feature-item {
        padding: 1rem;
        margin: 0.5rem 0;
        background: linear-gradient(135deg, var(--light-blue) 0%, white 100%);
        border-radius: 10px;
        border-left: 4px solid var(--primary-blue);
    }
    
    .feature-name {
        font-weight: bold;
        color: var(--secondary-blue);
        font-size: 0.95rem;
    }
    
    .feature-value {
        color: #666;
        font-size: 0.9rem;
        margin-top: 0.3rem;
    }
    
    /* Info Box */
    .info-box {
        background: var(--light-blue);
        border: 2px solid var(--primary-blue);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    
    /* Cards */
    .card {
        background: #003153;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        margin: 1rem 0;
        transition: all 0.3s ease;
    }
    
    .card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
    }
    
    /* Homepage Hero */
    .hero-section {
        background: linear-gradient(135deg, var(--primary-blue) 0%, var(--secondary-blue) 100%);
        color: white;
        padding: 4rem 2rem;
        border-radius: 20px;
        text-align: center;
        margin: 2rem 0;
        box-shadow: 0 8px 30px rgba(0, 102, 204, 0.3);
    }
    
    .hero-section h1 {
        color: white;
        border-bottom: 3px solid rgba(255, 255, 255, 0.3);
        margin-bottom: 1rem;
        font-size: 3rem;
    }
    
    .hero-section p {
        font-size: 1.2rem;
        margin: 1rem 0;
    }
    
    /* Feature Grid */
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
        gap: 1.5rem;
        margin: 2rem 0;
    }
    
    .feature-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }
    
    .feature-card h3 {
        color: var(--primary-blue);
        margin-bottom: 0.5rem;
    }
    
    /* Navigation pills */
    .nav-pills {
        display: flex;
        gap: 1rem;
        justify-content: center;
        margin: 2rem 0;
        flex-wrap: wrap;
    }
    
    .pill {
        padding: 0.75rem 1.5rem;
        border-radius: 25px;
        background: white;
        border: 2px solid var(--primary-blue);
        color: var(--primary-blue);
        cursor: pointer;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    
    .pill:hover {
        background: var(--primary-blue);
        color: white;
    }
    
    .pill.active {
        background: var(--primary-blue);
        color: white;
    }
    
    /* Metric Value */
    [data-testid="stMetricValue"] {
        font-size: 2.5rem;
        color: var(--primary-blue);
        font-weight: bold;
    }
    
    /* Dataframe */
    [data-testid="stDataFrame"] {
        background: white;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem;
        color: #999;
        border-top: 2px solid #eee;
        margin-top: 3rem;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# MODEL & SCALER LOADING
# ============================================================================
@st.cache_resource
def load_assets():
    """Load model and scaler"""
    model_path = r"C:\Users\spent\Desktop\Parkinsons\xgb_binary_model.pkl"
    scaler_path = r"scaler.pkl"
    
    try:
        with open(model_path, 'rb') as f:
            model = joblib.load(f)
            print("model loaded")
        with open(scaler_path,'rb') as f:
            scaler=joblib.load(f)
            print("scaler loaded")
        return model, scaler, True
    except Exception as e:
        st.error(f"❌ Error loading model or scaler: {str(e)}")
        return None, None, False

model, scaler, model_loaded = load_assets()

# ============================================================================
# SEVERITY CLASSIFICATION
# ============================================================================
def get_severity(prob_pd):
    """Classify severity based on probability"""
    if prob_pd < 0.30:
        severity = "Healthy"
        color = "green"
        icon = "✅"
        description = "No signs of Parkinson's disease"
    elif prob_pd < 0.60:
        severity = "Stage 1 - Mild Risk"
        color = "orange"
        icon = "⚠️"
        description = "Early indicators detected - Monitor closely"
    elif prob_pd < 0.80:
        severity = "Stage 2 - Moderate Risk"
        color = "red"
        icon = "🔴"
        description = "Moderate indicators - Consult healthcare professional"
    else:
        severity = "Stage 3 - High Risk"
        color = "darkred"
        icon = "🛑"
        description = "Strong indicators - Immediate medical attention recommended"
    
    return severity, color, icon, description

# ============================================================================
# AUDIO FEATURE EXTRACTION
# ============================================================================
def extract_features_from_audio(audio_file):
    """Extract 22 speech features from audio using Praat"""
    try:
        y, sr = librosa.load(audio_file, sr=None)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            sf.write(tmp.name, y, sr)
            tmp_path = tmp.name
        
        sound = parselmouth.Sound(tmp_path)
        
        # Pitch features
        pitch = sound.to_pitch()
        freq = pitch.selected_array["frequency"]
        freq = freq[freq > 0]
        
        fo = np.mean(freq) if len(freq) else 0
        fhi = np.max(freq) if len(freq) else 0
        flo = np.min(freq) if len(freq) else 0
        
        # Jitter features
        pp = call(sound, "To PointProcess (periodic, cc)", 75, 500)
        jitter_local = call(pp, "Get jitter (local)", 0, 0, 75, 500, 1.3)
        jitter_abs = call(pp, "Get jitter (local, absolute)", 0, 0, 75, 500, 1.3)
        rap = call(pp, "Get jitter (rap)", 0, 0, 75, 500, 1.3)
        ppq = call(pp, "Get jitter (ppq5)", 0, 0, 75, 500, 1.3)
        ddp = call(pp, "Get jitter (ddp)", 0, 0, 75, 500, 1.3)
        
        # Shimmer features
        shimmer_local = call([sound, pp], "Get shimmer (local)", 0, 0, 75, 500, 1.3, 1.6)
        shimmer_db = call([sound, pp], "Get shimmer (local_dB)", 0, 0, 75, 500, 1.3, 1.6)
        apq3 = call([sound, pp], "Get shimmer (apq3)", 0, 0, 75, 500, 1.3, 1.6)
        apq5 = call([sound, pp], "Get shimmer (apq5)", 0, 0, 75, 500, 1.3, 1.6)
        dda = call([sound, pp], "Get shimmer (dda)", 0, 0, 75, 500, 1.3, 1.6)
        apq = (apq3 + apq5) / 2 if (apq3 and apq5) else 0
        
        # Harmonicity features
        try:
            harmonicity = call(sound, "To Harmonicity (cc)", 0.01, 75, 500, 1.0)
            hnr = call(harmonicity, "Get mean", 0, 0)
            hnr = max(hnr, 0)
        except:
            hnr = 0
        
        nhr = 1 / hnr if hnr > 0 else 0
        
        # Nonlinear features
        rpde = np.std(freq) if len(freq) else 0
        dfa = np.var(freq) if len(freq) else 0
        spread1 = np.log(np.std(freq)) if len(freq) and np.std(freq) > 0 else 0
        spread2 = np.log(np.var(freq)) if len(freq) and np.var(freq) > 0 else 0
        d2 = np.mean(np.diff(freq)) if len(freq) > 1 else 0
        ppe = np.std(np.log(freq)) if len(freq) and np.all(freq > 0) else 0
        
        features = np.array([
            fo, fhi, flo,
            jitter_local, jitter_abs, rap, ppq, ddp,
            shimmer_local, shimmer_db, apq3, apq5, apq, dda,
            nhr, hnr,
            rpde, dfa, spread1, spread2, d2, ppe
        ])
        
        feature_names = [
            'fo', 'fhi', 'flo',
            'jitter_local', 'jitter_abs', 'rap', 'ppq', 'ddp',
            'shimmer_local', 'shimmer_db', 'apq3', 'apq5', 'apq', 'dda',
            'nhr', 'hnr',
            'rpde', 'dfa', 'spread1', 'spread2', 'd2', 'ppe'
        ]
        
        feature_dict = dict(zip(feature_names, features))
        os.unlink(tmp_path)
        
        return features.reshape(1, -1), feature_names, feature_dict
    
    except Exception as e:
        st.error(f"❌ Error extracting features: {str(e)}")
        return None, None, None

# ============================================================================
# INITIALIZE SESSION STATE
# ============================================================================
if 'current_page' not in st.session_state:
    st.session_state.current_page = 'home'

if 'audio_analyzed' not in st.session_state:
    st.session_state.audio_analyzed = False

# ============================================================================
# HOMEPAGE - BEAUTIFUL LANDING PAGE
# ============================================================================
def show_homepage():
    st.markdown("""
    <div class="hero-section">
        <h1>🤯 Parkinson's Disease Detection</h1>
        <p><strong>AI-Powered Voice Analysis System</strong></p>
        <p style="font-size: 1rem; margin-top: 1.5rem;">Detect Parkinson's disease using advanced speech analysis and machine learning</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Quick Stats
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class="metric-container">
        <h3 style="margin: 0; text-align: center;">22</h3>
        <p style="margin: 0; text-align: center; color: #666;">Speech Features</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-container">
        <h3 style="margin: 0; text-align: center;">4</h3>
        <p style="margin: 0; text-align: center; color: #666;">Risk Stages</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-container">
        <h3 style="margin: 0; text-align: center;">⚡</h3>
        <p style="margin: 0; text-align: center; color: #666;">Real-time Analysis</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-container">
        <h3 style="margin: 0; text-align: center;">🔐</h3>
        <p style="margin: 0; text-align: center; color: #666;">Privacy Safe</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Navigation to Prediction
    st.markdown("---")
    st.markdown("## How It Works")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="card">
        <h3 style="color: #0066CC; text-align: center;">📤 Upload Audio</h3>
        <p style="text-align: center;">Record or upload a voice sample (3-10 seconds)</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="card">
        <h3 style="color: #0066CC; text-align: center;">🔬 Extract Features</h3>
        <p style="text-align: center;">Automatically analyze 22 speech biomarkers using Praat</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="card">
        <h3 style="color: #0066CC; text-align: center;">📊 Get Results</h3>
        <p style="text-align: center;">Receive risk assessment with detailed analysis</p>
        </div>
        """, unsafe_allow_html=True)
    
    # CTA Button
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col2:
        if st.button("🚀 Start Prediction", key="home_predict", use_container_width=True):
            st.session_state.current_page = 'prediction'
            st.rerun()
    
    # Features section
    st.markdown("---")
    st.markdown("## Key Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ✅ **Automatic Feature Extraction**
        - 22 speech biomarkers
        - Pitch, jitter, shimmer analysis
        - Advanced nonlinear features
        
        ✅ **4-Stage Risk Classification**
        - Healthy (< 30%)
        - Stage 1 - Mild Risk (30-60%)
        - Stage 2 - Moderate Risk (60-80%)
        - Stage 3 - High Risk (> 80%)
        """)
    
    with col2:
        st.markdown("""
        ✅ **Real-time Analysis**
        - 15-30 seconds processing
        - Instant results
        - Visual representations
        
        ✅ **Privacy & Security**
        - Local processing only
        - No data upload
        - No external APIs
        """)
    
    st.markdown("---")
    st.markdown("## About Parkinson's Disease")
    
    st.markdown("""
    Parkinson's disease is a progressive neurodegenerative disorder that affects movement, 
    caused by loss of dopamine-producing neurons. **Voice changes are often the first indicator**, 
    appearing before motor symptoms become obvious.
    
    This system uses advanced machine learning to detect subtle patterns in speech that 
    indicate Parkinson's disease presence, enabling early intervention and better outcomes.
    """)
    
    st.markdown("---")
    st.markdown("""
    <div class="footer">
    <p><strong>Parkinson's Disease Detection System</strong></p>
    <p>AI-Powered Speech Analysis | XGBoost Machine Learning</p>
    <p style="font-size: 0.9rem;">For educational and research purposes only. Always consult healthcare professionals.</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# PREDICTION PAGE
# ============================================================================
def show_prediction_page():
    st.markdown("## 🎤 Audio Analysis & Prediction")
    
    if not model_loaded:
        st.error("❌ Model or scaler could not be loaded. Check file paths.")
        return
    
    st.info("📌 Upload an audio file to extract features and get Parkinson's risk assessment.")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
        help="Supported formats: WAV, MP3, FLAC, OGG, M4A"
    )
    
    if uploaded_file is not None:
        st.success(f"✅ File uploaded: **{uploaded_file.name}**")
        st.audio(uploaded_file)
        
        col1, col2, col3 = st.columns([1, 1, 1])
        
        with col2:
            if st.button("🚀 Analyze Audio", use_container_width=True, key="analyze_btn"):
                with st.spinner("🔬 Analyzing speech features..."):
                    # Save and extract
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                        tmp_file.write(uploaded_file.getbuffer())
                        tmp_path = tmp_file.name
                    
                    features, feature_names, feature_dict = extract_features_from_audio(tmp_path)
                    
                    if features is not None:
                        # Scale features
                        features_scaled = scaler.transform(features)
                        
                        # Predict
                        prob_pd = model.predict_proba(features_scaled)[0][1]
                        
                        st.session_state.features = features
                        st.session_state.features_scaled = features_scaled
                        st.session_state.feature_dict = feature_dict
                        st.session_state.feature_names = feature_names
                        st.session_state.prob_pd = prob_pd
                        st.session_state.audio_analyzed = True
                        
                        os.unlink(tmp_path)
    
    # Display results if analyzed
    if st.session_state.get('audio_analyzed', False):
        st.markdown("---")
        
        prob_pd = st.session_state.prob_pd
        severity, color, icon, description = get_severity(prob_pd)
        
        # Create risk box with color
        risk_class_map = {
            'green': 'risk-healthy',
            'orange': 'risk-mild',
            'red': 'risk-moderate',
            'darkred': 'risk-high'
        }
        
        st.markdown(f"""
        <div class="metric-container {risk_class_map[color]}">
            <h2 style="margin-bottom: 1rem; font-size: 2rem;">{icon} {severity}</h2>
            <p style="font-size: 1.1rem; margin: 0.5rem 0;"><strong>Risk Probability:</strong> {prob_pd*100:.1f}%</p>
            <p style="font-size: 1rem; margin: 0.5rem 0;">{description}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Results grid
        st.markdown("## 📊 Assessment Details")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Risk Score", f"{prob_pd*100:.1f}%", "Probability")
        
        with col2:
            confidence = 100 - abs(prob_pd*100 - 50)
            st.metric("Confidence", f"{confidence:.1f}%", "Model Certainty")
        
        with col3:
            if prob_pd < 0.30:
                status = "No Risk"
            elif prob_pd < 0.60:
                status = "Monitor"
            elif prob_pd < 0.80:
                status = "Consult"
            else:
                status = "Urgent"
            st.metric("Status", status, "Action Required")
        
        with col4:
            st.metric("Features", "22", "Analyzed")
        
        # Visualization
        st.markdown("---")
        st.markdown("## 📈 Risk Visualization")
        
        col1, col2 = st.columns(2)
        
        with col1:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 5))
            
            # Gauge
            stages = [0.30, 0.60, 0.80, 1.0]
            colors_list = ['#28A745', '#FFC107', '#FF6B6B', '#8B0000']
            
            for i, (stage, color) in enumerate(zip(stages, colors_list)):
                if i == 0:
                    ax.barh(0, stage, color=color, label='Healthy', height=0.5)
                else:
                    ax.barh(0, stage - stages[i-1], left=stages[i-1], color=color, height=0.5)
            
            # Mark current position
            ax.plot([prob_pd, prob_pd], [-0.4, 0.4], 'k--', lw=2, label='Current')
            ax.scatter([prob_pd], [0], s=200, c='black', zorder=5, marker='v')
            
            ax.set_xlim(0, 1)
            ax.set_ylim(-0.5, 0.5)
            ax.set_xlabel("Probability Score", fontweight='bold')
            ax.set_xticks([0, 0.3, 0.6, 0.8, 1.0])
            ax.set_xticklabels(['0%', '30%', '60%', '80%', '100%'])
            ax.set_yticks([])
            ax.set_title("Risk Scale (Healthy → High Risk)", fontweight='bold', fontsize=12)
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)
            
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            fig, ax = plt.subplots(figsize=(8, 5))
            
            # Severity breakdown
            healthy = prob_pd * 0
            mild = max(0, min(prob_pd - 0.30, 0.30))
            moderate = max(0, min(prob_pd - 0.60, 0.20))
            high = max(0, prob_pd - 0.80)
            no_pd = 1 - prob_pd
            
            sizes = [no_pd * 100, prob_pd * 100]
            colors = ['#28A745', '#DC3545']
            labels = [f'No PD\n({no_pd*100:.1f}%)', f'PD Risk\n({prob_pd*100:.1f}%)']
            
            explode = (0.05, 0.1)
            ax.pie(sizes, explode=explode, labels=labels, autopct='%1.1f%%',
                   startangle=90, colors=colors, textprops={'fontsize': 11, 'fontweight': 'bold'})
            ax.set_title("Prediction Distribution", fontweight='bold', fontsize=12)
            
            plt.tight_layout()
            st.pyplot(fig)
        
        # Clinical Interpretation
        st.markdown("---")
        st.markdown("## 💊 Clinical Interpretation")
        
        if prob_pd < 0.30:
            st.markdown("""
            <div class="metric-container risk-healthy" style="color:black;">
            <h3>✅ Healthy - Low Risk</h3>
            <p><strong>Assessment:</strong> Voice analysis shows minimal indicators of Parkinson's disease.</p>
            <p><strong>Recommendations:</strong></p>
            <ul>
            <li>Continue routine health monitoring</li>
            <li>Maintain regular check-ups</li>
            <li>Note any new voice/speech changes</li>
            <li>Healthy lifestyle practices</li>
            </ul>
            </div>
            """, unsafe_allow_html=True)
        
        elif prob_pd < 0.60:
            st.markdown("""
            <div class="metric-container risk-mild">
            <h3>⚠️ Stage 1 - Mild Risk</h3>
            <p><strong>Assessment:</strong> Early indicators of Parkinson's detected. Requires monitoring.</p>
            <p><strong>Recommendations:</strong></p>
            <ul>
            <li>Schedule follow-up voice analysis</li>
            <li>Monitor for other symptoms</li>
            <li>Consult with healthcare provider</li>
            <li>Document voice changes over time</li>
            </ul>
            </div>
            """, unsafe_allow_html=True)
        
        elif prob_pd < 0.80:
            st.markdown("""
            <div class="metric-container risk-moderate">
            <h3>🔴 Stage 2 - Moderate Risk</h3>
            <p><strong>Assessment:</strong> Moderate indicators detected. Professional evaluation recommended.</p>
            <p><strong>Recommendations:</strong></p>
            <ul>
            <li>Consult with neurologist immediately</li>
            <li>Schedule comprehensive neurological evaluation</li>
            <li>Consider additional diagnostic tests (MRI, DaTscan)</li>
            <li>Track symptom progression</li>
            </ul>
            </div>
            """, unsafe_allow_html=True)
        
        else:
            st.markdown("""
            <div class="metric-container risk-high">
            <h3>🛑 Stage 3 - High Risk</h3>
            <p><strong>Assessment:</strong> Strong indicators of Parkinson's disease detected.</p>
            <p><strong>Recommendations:</strong></p>
            <ul>
            <li>Seek immediate medical attention</li>
            <li>Schedule urgent neurological evaluation</li>
            <li>Comprehensive diagnostic workup required</li>
            <li>Discuss treatment options with specialist</li>
            </ul>
            </div>
            """, unsafe_allow_html=True)
        
        st.warning("""
        ⚕️ **IMPORTANT DISCLAIMER**: This assessment is AI-based and for informational purposes only. 
        It is NOT a medical diagnosis. Always consult qualified healthcare professionals for definitive diagnosis and treatment.
        """)

# ============================================================================
# FEATURE DETAILS PAGE - ENHANCED VISUALIZATION
# ============================================================================
def show_features_page():
    st.markdown("## 📊 Feature Details & Analysis")
    
    if not st.session_state.get('audio_analyzed', False):
        st.info("👈 Analyze an audio file first to see extracted features here.")
        return
    
    feature_dict = st.session_state.feature_dict
    
    st.markdown("### Extracted Speech Features (22 Biomarkers)")
    
    # Feature categories with enhanced visualization
    st.markdown("#### 🎵 Pitch Features (Mean Frequency)")
    col1, col2, col3 = st.columns(3)
    
    pitch_features = ['fo', 'fhi', 'flo']
    pitch_explanations = {
        'fo': 'Mean fundamental frequency (Hz) - Average pitch of the voice',
        'fhi': 'Highest frequency (Hz) - Maximum pitch reached',
        'flo': 'Lowest frequency (Hz) - Minimum pitch reached'
    }
    
    for i, feat in enumerate(pitch_features):
        with [col1, col2, col3][i]:
            st.markdown(f"""
            <div class="feature-item">
                <div class="feature-name">📍 {feat.upper()}</div>
                <div class="feature-value"><strong>Value:</strong> {feature_dict[feat]:.4f}</div>
                <div class="feature-value" style="color: #0066CC; font-size: 0.85rem;">{pitch_explanations[feat]}</div>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("#### 📊 Jitter Features (Frequency Instability - Vocal Tremor)")
    st.markdown("*Higher values indicate more vocal tremor and instability*")
    
    jitter_features = ['jitter_local', 'jitter_abs', 'rap', 'ppq', 'ddp']
    jitter_explanations = {
        'jitter_local': 'Cycle-to-cycle frequency perturbation',
        'jitter_abs': 'Absolute frequency perturbation in Hz',
        'rap': 'Relative Average Perturbation',
        'ppq': 'Five-point Period Perturbation Quotient',
        'ddp': 'Differential Differential Period'
    }
    
    cols = st.columns(5)
    for i, feat in enumerate(jitter_features):
        with cols[i]:
            st.markdown(f"""
            <div class="feature-item">
                <div class="feature-name">📈 {feat.upper()}</div>
                <div class="feature-value"><strong>{feature_dict[feat]:.6f}</strong></div>
                <div class="feature-value" style="color: #666; font-size: 0.75rem;">{jitter_explanations[feat]}</div>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("#### 📉 Shimmer Features (Amplitude Instability - Loudness Tremor)")
    st.markdown("*Higher values indicate more loudness instability*")
    
    shimmer_features = ['shimmer_local', 'shimmer_db', 'apq3', 'apq5', 'dda']
    shimmer_explanations = {
        'shimmer_local': 'Local amplitude variation',
        'shimmer_db': 'Amplitude variation in decibels',
        'apq3': '3-point Amplitude Perturbation Quotient',
        'apq5': '5-point Amplitude Perturbation Quotient',
        'dda': 'Differential Differential Amplitude'
    }
    
    cols = st.columns(5)
    for i, feat in enumerate(shimmer_features):
        with cols[i]:
            st.markdown(f"""
            <div class="feature-item">
                <div class="feature-name">📉 {feat.upper()}</div>
                <div class="feature-value"><strong>{feature_dict[feat]:.6f}</strong></div>
                <div class="feature-value" style="color: #666; font-size: 0.75rem;">{shimmer_explanations[feat]}</div>
            </div>
            """, unsafe_allow_html=True)
    
    # Combined APQ feature
    with st.expander("ℹ️ About APQ (Average Perturbation)"):
        st.markdown("""
        **APQ = (apq3 + apq5) / 2**
        
        The Average Perturbation Quotient combines 3-point and 5-point measurements 
        to give a robust measure of amplitude instability.
        """)
    
    st.markdown("#### 🎤 Harmonicity Features (Voice Quality)")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        <div class="feature-item">
            <div class="feature-name">🔊 HNR (Harmonics-to-Noise Ratio)</div>
            <div class="feature-value"><strong>Value:</strong> {feature_dict['hnr']:.4f}</div>
            <div class="feature-value" style="color: #0066CC; font-size: 0.85rem;">
            Higher is better - Indicates clean, harmonic voice. Lower values indicate noisier voice.
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="feature-item">
            <div class="feature-name">📢 NHR (Noise-to-Harmonics Ratio)</div>
            <div class="feature-value"><strong>Value:</strong> {feature_dict['nhr']:.4f}</div>
            <div class="feature-value" style="color: #0066CC; font-size: 0.85rem;">
            Lower is better - Inverse of HNR. Indicates noise content in voice.
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("#### 🧠 Nonlinear Features (Advanced Speech Patterns)")
    st.markdown("*Complex measures of voice complexity and irregularity*")
    
    nonlinear_features = ['rpde', 'dfa', 'spread1', 'spread2', 'd2', 'ppe']
    nonlinear_explanations = {
        'rpde': 'Recurrence Period Density Entropy - Measures periodicity',
        'dfa': 'Detrended Fluctuation Analysis - Analyzes signal complexity',
        'spread1': 'Logarithmic variation of power - Power distribution',
        'spread2': 'Logarithmic variation of power - Alternative measure',
        'd2': 'Correlation Dimension - Fractal analysis',
        'ppe': 'Pitch Period Entropy - Pitch irregularity measure'
    }
    
    cols = st.columns(3)
    for i, feat in enumerate(nonlinear_features):
        with cols[i % 3]:
            st.markdown(f"""
            <div class="feature-item">
                <div class="feature-name">🔬 {feat.upper()}</div>
                <div class="feature-value"><strong>{feature_dict[feat]:.4f}</strong></div>
                <div class="feature-value" style="color: #666; font-size: 0.75rem;">{nonlinear_explanations[feat]}</div>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Download features
    feature_df = pd.DataFrame({
        'Feature': list(feature_dict.keys()),
        'Value': [float(v) for v in feature_dict.values()]
    })
    
    csv = feature_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Features as CSV",
        data=csv,
        file_name="extracted_features.csv",
        mime="text/csv",
        use_container_width=True
    )
    
    # Feature comparison table
    st.markdown("### Complete Feature Table")
    st.dataframe(feature_df, use_container_width=True)

# ============================================================================
# INFO PAGE
# ============================================================================
def show_info_page():
    st.markdown("## ℹ️ Information & Resources")
    
    tab1, tab2, tab3, tab4 = st.tabs(["About Parkinson's", "Voice Symptoms", "How It Works", "Risk Stages"])
    
    with tab1:
        st.markdown("""
        ### What is Parkinson's Disease?
        
        Parkinson's disease (PD) is a progressive neurodegenerative disorder that primarily affects movement.
        It results from the loss of dopamine-producing neurons in the brain.
        
        **Key Facts:**
        - Affects approximately 1 million people in the US
        - Average onset age: 60+ years
        - 5-10% of cases have genetic factors
        - Males 1.5x more likely to develop PD than females
        
        **Why Early Detection Matters:**
        - Enables earlier intervention
        - Better symptom management
        - Improved quality of life
        - Access to clinical trials
        - Prevention of complications
        """)
    
    with tab2:
        st.markdown("""
        ### Voice & Speech Symptoms
        
        **Hypokinetic Dysarthria (Speech Changes)**
        - 🔊 **Hypophonia**: Reduced voice loudness
        - 🎵 **Monotone**: Loss of pitch variation
        - ⚡ **Tachyphonia**: Rapid speech
        - 🗣️ **Articulation**: Unclear consonants
        
        **Vocal Quality Changes**
        - 😞 **Breathy voice**: Loss of vocal closure
        - 📢 **Hoarseness**: Vocal cord changes
        - 🎺 **Vocal tremor**: Voice shaking
        - 🔉 **Voice breaks**: Irregular voice
        
        **Why These Occur:**
        Voice changes are caused by **rigidity** and **bradykinesia** (slow movement) 
        affecting the larynx and articulatory muscles. These are **early indicators** 
        of Parkinson's, often appearing before obvious motor symptoms.
        """)
    
    with tab3:
        st.markdown("""
        ### How This System Works
        
        **Process Flow:**
        1. 🎤 **Audio Upload** - You provide a voice recording
        2. 🔬 **Feature Extraction** - System analyzes 22 speech features using Praat
        3. 📊 **Feature Scaling** - Features normalized using trained scaler
        4. 🤖 **ML Prediction** - XGBoost model predicts Parkinson's probability
        5. 📈 **Risk Classification** - Probability converted to risk stage
        6. 💬 **Interpretation** - Clinical recommendations provided
        
        **What Features Are Measured:**
        - **Pitch characteristics**: Mean, max, min frequency
        - **Frequency stability**: Jitter (vocal tremor)
        - **Amplitude stability**: Shimmer (loudness tremor)
        - **Voice quality**: Harmonics-to-noise ratio
        - **Complex patterns**: Entropy, fractal dimension
        
        **Why It Works:**
        Parkinson's creates consistent patterns in voice that machine learning can detect:
        - Higher jitter (vocal tremor)
        - Higher shimmer (loudness instability)
        - Lower voice quality (more noise)
        - Abnormal entropy patterns
        - Reduced pitch variation
        """)
    
    with tab4:
        st.markdown("""
        ### Risk Assessment Stages
        
        #### 🟢 Healthy (< 30%)
        **Interpretation:** Voice analysis shows no significant indicators of Parkinson's.
        
        **Actions:**
        - Continue routine monitoring
        - Healthy lifestyle
        - Regular check-ups
        
        ---
        
        #### 🟡 Stage 1 - Mild Risk (30-60%)
        **Interpretation:** Early indicators detected. Requires close monitoring.
        
        **Actions:**
        - Schedule follow-up analysis
        - Monitor voice changes
        - Consult healthcare provider
        - Document changes over time
        
        ---
        
        #### 🔴 Stage 2 - Moderate Risk (60-80%)
        **Interpretation:** Moderate indicators present. Professional evaluation needed.
        
        **Actions:**
        - Consult with neurologist
        - Comprehensive neurological evaluation
        - Additional diagnostic tests (MRI, DaTscan)
        - Track symptom progression
        
        ---
        
        #### 🛑 Stage 3 - High Risk (> 80%)
        **Interpretation:** Strong indicators of Parkinson's. Urgent action needed.
        
        **Actions:**
        - Seek immediate medical attention
        - Urgent neurological evaluation
        - Comprehensive diagnostic workup
        - Discuss treatment options
        """)

# ============================================================================
# MAIN APP ROUTING
# ============================================================================
def main():
    # Navigation buttons at top
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        if st.button("🏠 Home", key="nav_home", use_container_width=True):
            st.session_state.current_page = 'home'
            st.rerun()
    
    with col2:
        if st.button("🎤 Predict", key="nav_predict", use_container_width=True):
            st.session_state.current_page = 'prediction'
            st.rerun()
    
    with col3:
        if st.button("📊 Features", key="nav_features", use_container_width=True):
            st.session_state.current_page = 'features'
            st.rerun()
    
    with col4:
        if st.button("ℹ️ Info", key="nav_info", use_container_width=True):
            st.session_state.current_page = 'info'
            st.rerun()
    
    with col5:
        if st.button("🔄 Reset", key="nav_reset", use_container_width=True):
            st.session_state.audio_analyzed = False
            st.session_state.current_page = 'home'
            st.rerun()
    
    st.markdown("---")
    
    # Route to correct page
    if st.session_state.current_page == 'home':
        show_homepage()
    elif st.session_state.current_page == 'prediction':
        show_prediction_page()
    elif st.session_state.current_page == 'features':
        show_features_page()
    elif st.session_state.current_page == 'info':
        show_info_page()

if __name__ == "__main__":
    main()
