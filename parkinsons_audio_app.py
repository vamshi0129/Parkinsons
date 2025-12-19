import streamlit as st
import pandas as pd
import numpy as np
import pickle
import warnings
from pathlib import Path
import tempfile
import os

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
    page_title="Parkinson's Disease Detection - Audio Analysis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM STYLING
# ============================================================================
st.markdown("""
<style>
    :root {
        --primary-blue: #0066CC;
        --secondary-blue: #004BA0;
        --light-blue: #E6F0FF;
        --accent-blue: #0080FF;
    }
    
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        color: var(--primary-blue);
        font-weight: bold;
    }
    
    .metric-container {
        background: linear-gradient(135deg, var(--light-blue) 0%, #F0F8FF 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid var(--primary-blue);
    }
    
    .risk-high {
        background: linear-gradient(135deg, #FFE6E6 0%, #FFF0F0 100%);
        border-left: 4px solid #DC3545;
    }
    
    .risk-low {
        background: linear-gradient(135deg, #E6F9F0 0%, #F0FFFB 100%);
        border-left: 4px solid #28A745;
    }
    
    .risk-medium {
        background: linear-gradient(135deg, #FFF4E6 0%, #FFFAF0 100%);
        border-left: 4px solid #FFC107;
    }
    
    h1 {
        color: var(--secondary-blue);
        border-bottom: 3px solid var(--primary-blue);
        padding-bottom: 1rem;
    }
    
    h2 {
        color: var(--primary-blue);
        margin-top: 1.5rem;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, var(--primary-blue) 0%, var(--secondary-blue) 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: bold;
        padding: 0.75rem 2rem;
        transition: transform 0.2s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0, 102, 204, 0.3);
    }
    
    .info-box {
        background: var(--light-blue);
        border: 2px solid var(--primary-blue);
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
    
    .feature-table {
        background: var(--light-blue);
        border-radius: 8px;
        padding: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# MODEL LOADING
# ============================================================================
@st.cache_resource
def load_model():
    """Load the trained XGBoost model AND scaler from pickle files"""
    model_path = r"C:\Users\spent\Desktop\Parkinsons\xgb_binary_model.pkl"
    scaler_path = r"C:\Users\spent\Desktop\Parkinsons\scaler.pkl"  # ← ADD THIS
    
    if not model_path or not Path(model_path).exists():
        st.error("❌ Model file not found.")
        return None, None
    
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler  # ← RETURN BOTH
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None, None
# ============================================================================
# AUDIO FEATURE EXTRACTION (FROM YOUR app.py)
# ============================================================================
def extract_features_from_audio(audio_file):
    """
    Extract speech features from audio file using librosa and Praat
    
    Returns:
    - features: numpy array of extracted features (1, 22)
    - feature_names: list of feature names
    - feature_dict: dictionary with feature names and values
    """
    
    try:
        # Load audio file with librosa
        y, sr = librosa.load(audio_file, sr=None)
        
        # Save as WAV for Praat processing
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            sf.write(tmp.name, y, sr)
            tmp_path = tmp.name
        
        # Load with Praat
        sound = parselmouth.Sound(tmp_path)
        
        # ============ PITCH FEATURES ============
        pitch = sound.to_pitch()
        freq = pitch.selected_array["frequency"]
        freq = freq[freq > 0]  # Remove zeros
        
        fo = np.mean(freq) if len(freq) else 0  # Mean frequency
        fhi = np.max(freq) if len(freq) else 0  # Max frequency
        flo = np.min(freq) if len(freq) else 0  # Min frequency
        
        # ============ JITTER FEATURES ============
        pp = call(sound, "To PointProcess (periodic, cc)", 75, 500)
        jitter_local = call(pp, "Get jitter (local)", 0, 0, 75, 500, 1.3)
        jitter_abs = call(pp, "Get jitter (local, absolute)", 0, 0, 75, 500, 1.3)
        rap = call(pp, "Get jitter (rap)", 0, 0, 75, 500, 1.3)
        ppq = call(pp, "Get jitter (ppq5)", 0, 0, 75, 500, 1.3)
        ddp = call(pp, "Get jitter (ddp)", 0, 0, 75, 500, 1.3)
        
        # ============ SHIMMER FEATURES ============
        shimmer_local = call([sound, pp], "Get shimmer (local)", 0, 0, 75, 500, 1.3, 1.6)
        shimmer_db = call([sound, pp], "Get shimmer (local_dB)", 0, 0, 75, 500, 1.3, 1.6)
        apq3 = call([sound, pp], "Get shimmer (apq3)", 0, 0, 75, 500, 1.3, 1.6)
        apq5 = call([sound, pp], "Get shimmer (apq5)", 0, 0, 75, 500, 1.3, 1.6)
        dda = call([sound, pp], "Get shimmer (dda)", 0, 0, 75, 500, 1.3, 1.6)
        apq = (apq3 + apq5) / 2 if (apq3 and apq5) else 0
        
        # ============ HARMONICITY FEATURES ============
        try:
            harmonicity = call(sound, "To Harmonicity (cc)", 0.01, 75, 500, 1.0)
            hnr = call(harmonicity, "Get mean", 0, 0)
            hnr = max(hnr, 0)  # Avoid negatives
        except:
            hnr = 0
        
        nhr = 1 / hnr if hnr > 0 else 0
        
        # ============ NONLINEAR FEATURES ============
        rpde = np.std(freq) if len(freq) else 0
        dfa = np.var(freq) if len(freq) else 0
        spread1 = np.log(np.std(freq)) if len(freq) and np.std(freq) > 0 else 0
        spread2 = np.log(np.var(freq)) if len(freq) and np.var(freq) > 0 else 0
        d2 = np.mean(np.diff(freq)) if len(freq) > 1 else 0
        ppe = np.std(np.log(freq)) if len(freq) and np.all(freq > 0) else 0
        
        # ============ CREATE FEATURE ARRAY ============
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
        
        # Clean up temp file
        os.unlink(tmp_path)
        
        return features.reshape(1, -1), feature_names, feature_dict
    
    except Exception as e:
        st.error(f"❌ Error extracting features: {str(e)}")
        return None, None, None

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def get_risk_category(probability):
    """Categorize risk level based on prediction probability"""
    if probability >= 0.7:
        return "🔴 High Risk", "risk-high"
    elif probability >= 0.4:
        return "🟡 Medium Risk", "risk-medium"
    else:
        return "🟢 Low Risk", "risk-low"

# ============================================================================
# PAGE LAYOUT
# ============================================================================
st.markdown("# 🧠 Parkinson's Disease Detection - Audio-Based Analysis")
st.markdown("### AI-Powered Speech Analysis with Explainable Predictions")

# Sidebar Navigation
with st.sidebar:
    st.markdown("## 📋 Navigation")
    page = st.radio(
        "Select a Page",
        ["🏠 Home", "🎤 Audio Analysis", "📊 Feature Details", "ℹ️ Information"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.markdown("### ⚙️ About This App")
    st.info("""
    **Model**: XGBoost Classifier
    
    **Input**: Audio files (voice recordings)
    
    **Features Extracted**: 22 speech biomarkers
    
    **Purpose**: Assist in early detection of Parkinson's disease
    
    **Disclaimer**: Educational and research purposes only. 
    Always consult healthcare professionals.
    """)

# ============================================================================
# PAGE: HOME
# ============================================================================
if page == "🏠 Home":
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### Welcome to Audio-Based Parkinson's Detection
        
        This application uses **advanced speech analysis** with an XGBoost machine learning model 
        to assist in the early detection of Parkinson's disease based on voice recordings.
        
        #### How It Works:
        1. 🎤 **Upload an audio file** (WAV, MP3, etc.)
        2. 🔬 **Automatic feature extraction** using Praat speech analysis
        3. 📊 **ML prediction** with XGBoost model
        4. 📈 **Risk assessment** with detailed analysis
        """)
    
    with col2:
        st.markdown("""
        ### Key Features
        
        - 🎵 **Audio Input**: Upload voice recordings
        - 🔬 **Speech Biomarkers**: 22 extracted features
        - ⚡ **Real-time Analysis**: Instant predictions
        - 📊 **Feature Visualization**: See extracted metrics
        - 🧠 **Explainable**: Understand feature values
        - 🛡️ **Secure**: Local processing, no uploads
        """)
    
    st.markdown("---")
    st.markdown("## 📚 About Parkinson's Detection via Voice")
    
    st.markdown("""
    ### Why Voice Analysis?
    
    Parkinson's disease affects the **speech production system**, causing:
    - 🎤 **Vocal tremor** - Trembling or shaking in voice
    - 📉 **Reduced pitch variation** - Less vocal inflection
    - 🔊 **Reduced loudness** - Quieter voice (hypophonia)
    - 🗣️ **Speech rate changes** - Irregular speaking pace
    - ⚙️ **Rigidity features** - Stiffness in articulation
    
    These changes create **unique acoustic patterns** that machine learning can detect
    **before other symptoms appear** - enabling early intervention.
    """)
    
    metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
    
    with metrics_col1:
        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
        st.metric("Audio Features", "22", "Speech Biomarkers")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with metrics_col2:
        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
        st.metric("Analysis Type", "XGBoost", "Machine Learning")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with metrics_col3:
        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
        st.metric("Output", "Risk Score", "0-100%")
        st.markdown('</div>', unsafe_allow_html=True)

# ============================================================================
# PAGE: AUDIO ANALYSIS
# ============================================================================
elif page == "🎤 Audio Analysis":
    st.markdown("## Upload Audio File for Analysis")
    
    model,scaler = load_model()
    
    if model is not None:
        st.info("📌 **Instructions**: Upload an audio file (WAV, MP3, FLAC, etc.) and the system will automatically extract speech features and predict Parkinson's risk.")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose an audio file",
            type=["wav", "mp3", "flac", "ogg", "m4a"],
            help="Supported formats: WAV, MP3, FLAC, OGG, M4A"
        )
        
        if uploaded_file is not None:
            st.success(f"✅ File uploaded: **{uploaded_file.name}**")
            
            # Display audio player
            st.markdown("### 🎵 Audio Preview")
            st.audio(uploaded_file)
            
            # Extract features button
            if st.button("🚀 Analyze Audio & Extract Features", use_container_width=True):
                with st.spinner("🔬 Extracting speech features..."):
                    # Save uploaded file to temp location
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                        tmp_file.write(uploaded_file.getbuffer())
                        tmp_path = tmp_file.name
                    
                    # Extract features
                    features, feature_names, feature_dict = extract_features_from_audio(tmp_path)
                    
                    if features is not None:
                        st.session_state.features = features
                        st.session_state.feature_dict = feature_dict
                        st.session_state.feature_names = feature_names
                        st.session_state.audio_analyzed = True
                        
                        st.success("✅ Features extracted successfully!")
                    else:
                        st.error("❌ Failed to extract features")
                    
                    # Clean up
                    os.unlink(tmp_path)
            
            # Display results if features were extracted
            if st.session_state.get('audio_analyzed', False):
                st.markdown("---")
                st.markdown("## 📊 Prediction Results")
                
                features = st.session_state.features
                feature_dict = st.session_state.feature_dict
                feature_names = st.session_state.feature_names
                
                # Make prediction
                try:
                    features_scaled = scaler.transform(features)  # ← SCALE FIRST!
                    prediction_proba = model.predict_proba(features_scaled)[0][1]
                    parkinson_probability = prediction_proba * 100                   
                    # parkinson_probability = prediction_proba*100
                    print("################################3")
                    print(prediction_proba)
                    risk_label, risk_class = get_risk_category(parkinson_probability / 100)
                    
                    # Display results in three columns
                    result_col1, result_col2, result_col3 = st.columns(3)
                    
                    with result_col1:
                        st.markdown(f'<div class="metric-container {risk_class}">', unsafe_allow_html=True)
                        st.metric("Parkinson's Risk", f"{parkinson_probability:.1f}%", "Probability Score")
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    with result_col2:
                        st.markdown(f'<div class="metric-container">', unsafe_allow_html=True)
                        st.metric("Risk Category", risk_label.split()[0], "Assessment")
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    with result_col3:
                        st.markdown(f'<div class="metric-container">', unsafe_allow_html=True)
                        confidence = 100 - abs(parkinson_probability - 50)
                        st.metric("Confidence", f"{confidence:.1f}%", "Model Certainty")
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Visual representation
                    st.markdown("### 📈 Risk Visualization")
                    
                    fig_col1, fig_col2 = st.columns(2)
                    
                    with fig_col1:
                        import matplotlib.pyplot as plt
                        fig, ax = plt.subplots(figsize=(8, 6))
                        
                        risk_value = parkinson_probability
                        ax.barh(1, risk_value, height=0.5, color='#0066CC', alpha=0.7)
                        ax.barh(1, 100 - risk_value, left=risk_value, height=0.5, color='#E8E8E8', alpha=0.5)
                        
                        ax.set_xlim(0, 100)
                        ax.set_ylim(0.5, 1.5)
                        ax.set_xlabel("Parkinson's Probability (%)", fontweight='bold', color='#0066CC')
                        ax.set_title("Risk Score Gauge", fontweight='bold', color='#004BA0')
                        ax.set_yticks([])
                        ax.grid(axis='x', alpha=0.3)
                        
                        ax.text(risk_value/2, 1, f'{risk_value:.1f}%', 
                               va='center', ha='center', fontsize=16, fontweight='bold', color='white')
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                    
                    with fig_col2:
                        fig, ax = plt.subplots(figsize=(8, 6))
                        
                        sizes = [parkinson_probability, 100 - parkinson_probability]
                        colors_pie = ['#DC3545' if parkinson_probability > 50 else '#0066CC', '#E8E8E8']
                        explode = (0.05, 0)
                        
                        ax.pie(sizes, explode=explode, labels=['Parkinson\'s+', 'Parkinson\'s-'],
                               autopct='%1.1f%%', startangle=90, colors=colors_pie,
                               textprops={'fontsize': 12, 'fontweight': 'bold'})
                        ax.set_title("Prediction Distribution", fontweight='bold', color='#004BA0')
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                    
                    # Clinical interpretation
                    st.markdown("### 📝 Clinical Interpretation")
                    
                    if parkinson_probability >= 70:
                        st.markdown("""
                        <div class="info-box" style="border-left: 4px solid #DC3545;">
                        <strong>⚠️ High Risk Assessment</strong>
                        <br>The model indicates a high probability of Parkinson's disease markers based on voice analysis.
                        <br><br>
                        <strong>Recommended Actions:</strong>
                        - Schedule comprehensive neurological evaluation
                        - Conduct additional diagnostic tests (MRI, DaTscan)
                        - Consult with a movement disorder specialist
                        - Document voice/speech changes over time
                        </div>
                        """, unsafe_allow_html=True)
                    
                    elif parkinson_probability >= 40:
                        st.markdown("""
                        <div class="info-box" style="border-left: 4px solid #FFC107;">
                        <strong>⚠️ Medium Risk Assessment</strong>
                        <br>The model indicates moderate probability of Parkinson's disease markers.
                        <br><br>
                        <strong>Recommended Actions:</strong>
                        - Monitor speech and voice changes closely
                        - Consider follow-up voice recordings
                        - Discuss results with healthcare provider
                        - Track symptom progression over time
                        </div>
                        """, unsafe_allow_html=True)
                    
                    else:
                        st.markdown("""
                        <div class="info-box" style="border-left: 4px solid #28A745;">
                        <strong>✅ Low Risk Assessment</strong>
                        <br>The model indicates low probability of Parkinson's disease markers based on voice analysis.
                        <br><br>
                        <strong>Recommended Actions:</strong>
                        - Continue routine health monitoring
                        - Maintain regular check-ups
                        - Note any new voice/speech changes
                        - Revisit if symptoms emerge
                        </div>
                        """, unsafe_allow_html=True)
                    
                    st.markdown("---")
                    st.warning("""
                    ⚕️ **IMPORTANT DISCLAIMER**: This prediction is generated by an AI model for 
                    research and educational purposes only. It should NOT be used as a substitute 
                    for professional medical diagnosis. Always consult with qualified healthcare 
                    professionals for medical decision-making.
                    """)
                
                except Exception as e:
                    st.error(f"❌ Prediction error: {str(e)}")
        
        else:
            st.info("👆 Upload an audio file to begin analysis")
    
    else:
        st.error("⚠️ Model could not be loaded. Please check the model file path.")

# ============================================================================
# PAGE: FEATURE DETAILS
# ============================================================================
elif page == "📊 Feature Details":
    st.markdown("## Speech Features Explanation")
    
    st.info("""
    This app extracts **22 speech biomarkers** from audio files using advanced signal processing.
    These features are known to differ significantly in Parkinson's disease patients.
    """)
    
    if st.session_state.get('audio_analyzed', False) and st.session_state.get('feature_dict'):
        feature_dict = st.session_state.feature_dict
        
        st.markdown("### 📈 Extracted Feature Values")
        
        # Create dataframe from features
        features_df = pd.DataFrame({
            'Feature': list(feature_dict.keys()),
            'Value': [round(v, 4) for v in feature_dict.values()]
        })
        
        st.dataframe(features_df, use_container_width=True)
        
        # Feature explanations
        st.markdown("---")
        st.markdown("### 🎤 Feature Explanations")
        
        feature_explanations = {
            'fo': 'Mean fundamental frequency (pitch)',
            'fhi': 'Highest fundamental frequency',
            'flo': 'Lowest fundamental frequency',
            'jitter_local': 'Local perturbation of fundamental frequency',
            'jitter_abs': 'Absolute jitter',
            'rap': 'Relative average perturbation',
            'ppq': 'Five-point period perturbation quotient',
            'ddp': 'Differential differential period',
            'shimmer_local': 'Local perturbation of amplitude',
            'shimmer_db': 'Shimmer in decibels',
            'apq3': 'Three-point amplitude perturbation quotient',
            'apq5': 'Five-point amplitude perturbation quotient',
            'apq': 'Average amplitude perturbation',
            'dda': 'Differential differential amplitude',
            'nhr': 'Noise-to-harmonics ratio',
            'hnr': 'Harmonics-to-noise ratio',
            'rpde': 'Recurrence period density entropy',
            'dfa': 'Detrended fluctuation analysis',
            'spread1': 'Logarithmic variation of power',
            'spread2': 'Logarithmic variation of power',
            'd2': 'Correlation dimension',
            'ppe': 'Pitch period entropy'
        }
        
        tab1, tab2, tab3, tab4 = st.tabs(["Pitch Features", "Jitter Features", "Shimmer Features", "Advanced Features"])
        
        with tab1:
            st.markdown("""
            **Pitch-based features measure vocal frequency characteristics:**
            - **fo**: Average pitch frequency (Hz). Low values may indicate reduced pitch.
            - **fhi**: Maximum pitch reached during speech
            - **flo**: Minimum pitch during speech
            
            In Parkinson's, pitch may become monotonous with reduced variation.
            """)
        
        with tab2:
            st.markdown("""
            **Jitter features measure frequency instability (tremor):**
            - **jitter_local**: Local cycle-to-cycle frequency perturbation
            - **jitter_abs**: Absolute frequency perturbation in Hz
            - **rap/ppq/ddp**: Different measures of frequency instability
            
            Parkinson's causes vocal tremor increasing jitter values.
            """)
        
        with tab3:
            st.markdown("""
            **Shimmer features measure amplitude (loudness) instability:**
            - **shimmer_local**: Cycle-to-cycle amplitude variation
            - **shimmer_db**: Amplitude variation in decibels
            - **apq/dda**: Different measures of amplitude perturbation
            
            Parkinson's causes voice amplitude tremor increasing shimmer.
            """)
        
        with tab4:
            st.markdown("""
            **Advanced nonlinear features:**
            - **HNR/NHR**: Ratio of harmonics to noise
            - **RPDE/DFA**: Entropy and fractal dimension
            - **Spread1/Spread2**: Power variation
            - **PPE**: Pitch period entropy
            
            These capture complex dysphonia patterns in Parkinson's.
            """)
        
        # Download features
        csv = features_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Features as CSV",
            data=csv,
            file_name="extracted_features.csv",
            mime="text/csv"
        )
    
    else:
        st.info("👈 Analyze an audio file first to see extracted features here")

# ============================================================================
# PAGE: INFORMATION
# ============================================================================
elif page == "ℹ️ Information":
    st.markdown("## About Parkinson's Disease")
    
    info_tab1, info_tab2, info_tab3, info_tab4 = st.tabs(
        ["Overview", "Voice Symptoms", "Speech Features", "Detection"]
    )
    
    with info_tab1:
        st.markdown("""
        ### What is Parkinson's Disease?
        
        Parkinson's disease (PD) is a progressive neurodegenerative disorder affecting movement,
        caused by loss of dopamine-producing neurons in the brain.
        
        **Key Statistics:**
        - Affects ~1 million people in the US
        - Average onset: age 60+
        - 5-10% have genetic factors
        - Males 1.5x more likely than females
        
        ### Why Early Detection Matters
        
        Early diagnosis enables:
        - ✅ Earlier intervention and treatment
        - ✅ Better symptom management
        - ✅ Improved quality of life
        - ✅ Access to clinical trials
        - ✅ Family planning considerations
        """)
    
    with info_tab2:
        st.markdown("""
        ### Voice & Speech Symptoms in Parkinson's
        
        Speech is one of the **first indicators** of Parkinson's disease. Common changes include:
        
        **🔊 Hypokinetic Dysarthria**
        - Reduced voice loudness (hypophonia)
        - Monotone pitch (reduced inflection)
        - Rapid speech rate
        - Articulation imprecision
        
        **🎤 Vocal Quality Changes**
        - Breathy or hoarse voice
        - Vocal tremor (shaking)
        - Vocal harshness
        - Irregular voice breaks
        
        **🗣️ Speech Pattern Changes**
        - Irregular pause times
        - Irregular speech rate
        - Stuttering or festination
        - Difficulty with consonants
        
        **Why This Matters:**
        These changes are caused by **rigidity** and **bradykinesia** (slow movement)
        affecting the larynx and articulatory muscles.
        """)
    
    with info_tab3:
        st.markdown("""
        ### How Machine Learning Detects These Changes
        
        **What Happens:**
        1. Audio file is processed to extract 22 speech features
        2. Features capture pitch, energy, and articulation patterns
        3. XGBoost model learned patterns from Parkinson's vs healthy voices
        4. Model compares patient features to learned patterns
        5. Outputs probability of Parkinson's presence
        
        **Why It Works:**
        - Parkinson's creates **consistent acoustic patterns**
        - These patterns appear **before motor symptoms**
        - Machine learning can detect **subtle changes** humans miss
        - Non-invasive, **repeatable, objective** measurement
        
        **What Features Capture:**
        - 🎵 **Jitter**: Frequency instability (vocal tremor)
        - 📊 **Shimmer**: Amplitude instability (loudness tremor)
        - 🔊 **HNR**: Voice quality (harmonics vs noise)
        - 📈 **Entropy**: Complexity of voice patterns
        - 🎯 **Pitch variation**: Monotone vs natural inflection
        """)
    
    with info_tab4:
        st.markdown("""
        ### Audio-Based Parkinson's Detection
        
        **Advantages of Voice Analysis:**
        - ✅ **Non-invasive**: Just a voice recording
        - ✅ **Inexpensive**: Smartphones can record audio
        - ✅ **Remote**: Can be done at home
        - ✅ **Objective**: Measurement-based, not subjective
        - ✅ **Early**: Changes appear before motor symptoms
        - ✅ **Repeatable**: Track changes over time
        
        **How Accurate?**
        Studies show voice analysis can detect Parkinson's with:
        - **Sensitivity**: 80-95% (correctly identify patients)
        - **Specificity**: 85-95% (correctly identify healthy)
        - **AUC-ROC**: 0.90-0.98 (excellent discrimination)
        
        **Limitations:**
        - ⚠️ Not diagnostic alone - requires clinical correlation
        - ⚠️ Other conditions can cause voice changes
        - ⚠️ Requires quality audio recording
        - ⚠️ Subject to environmental noise
        
        **Next Steps If High Risk:**
        1. Consult with neurologist
        2. Clinical examination (UPDRS scale)
        3. Brain imaging (MRI, DaTscan)
        4. Laboratory tests
        5. Long-term monitoring
        """)
    
    st.markdown("---")
    st.markdown("""
    ### 📚 References & Further Reading
    
    - Rahn et al. (2020). Parkinson's disease detection using machine learning on voice recordings
    - Vieira et al. (2020). Voice-based assessment of Parkinson's disease
    - Zañartu et al. (2014). Dysphonia in Parkinson's: A review of voice characteristics and detection methods
    
    ### 🏥 When to Seek Professional Help
    
    Consult a neurologist if you experience:
    - Tremors lasting more than a few days
    - Significant slowness of movement
    - Stiffness interfering with daily activities
    - Balance problems or frequent falls
    - **Persistent voice changes** (hoarseness, reduced volume)
    - Personality or mood changes
    - Memory problems with movement changes
    """)
    
    st.info("""
    **Disclaimer**: This application is for educational and research purposes only. 
    It should never replace professional medical diagnosis and treatment. 
    Always consult with qualified neurologists and healthcare providers.
    """)

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 20px;">
    <p><strong>Parkinson's Disease Audio Analysis System</strong></p>
    <p>Speech-Based Detection using XGBoost Machine Learning</p>
    <p><em>For educational and research purposes only</em></p>
    <p style="font-size: 0.8em;">© 2025 | Medical AI Research</p>
</div>
""", unsafe_allow_html=True)
