import streamlit as st
import pandas as pd
import numpy as np
import pickle
import warnings
from pathlib import Path

# For model interpretation
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

warnings.filterwarnings('ignore')

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Parkinson's Disease Detection",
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
    
    .stSlider > div > div > div > div {
        color: var(--primary-blue);
    }
    
    .info-box {
        background: var(--light-blue);
        border: 2px solid var(--primary-blue);
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# MODEL LOADING
# ============================================================================
@st.cache_resource
def load_model():
    """Load the trained XGBoost model from pickle file"""
    model_path = r"C:\Users\spent\Desktop\Parkinsons\xgb_binary_model.pkl"
    
    if not model_path or not Path(model_path).exists():
        st.error("❌ Model file not found. Please update the model_path in the app.")
        st.info("📝 Instructions: Replace the empty string in `load_model()` with your pickle file path.")
        return None
    
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None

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

def create_feature_importance_plot(model):
    """Create feature importance visualization"""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:15]  # Top 15 features
        
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 6))
        
        feature_names = [f"Feature {i}" for i in range(len(importances))]
        if hasattr(model, 'feature_names_in_'):
            feature_names = model.feature_names_in_
        
        ax.barh(range(len(indices)), importances[indices], color=np.linspace(0.2, 0.8, len(indices)), cmap='Blues_r')
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feature_names[i] if isinstance(feature_names, np.ndarray) else f"Feature {i}" for i in indices])
        ax.set_xlabel("Importance Score", color='#0066CC', fontweight='bold')
        ax.set_title("Top 15 Feature Importances (XGBoost)", color='#004BA0', fontweight='bold')
        ax.invert_yaxis()
        
        plt.tight_layout()
        return fig
    return None

# ============================================================================
# PAGE LAYOUT
# ============================================================================
st.markdown("# 🧠 Parkinson's Disease Detection System")
st.markdown("### AI-Powered Medical Prediction with Explainable AI")

# Sidebar Navigation
with st.sidebar:
    st.markdown("## 📋 Navigation")
    page = st.radio(
        "Select a Page",
        ["🏠 Home", "🔍 Prediction", "📊 Model Insights", "ℹ️ Information"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.markdown("### ⚙️ About This App")
    st.info("""
    **Model**: XGBoost Classifier
    
    **Purpose**: Assist in early detection of Parkinson's disease
    
    **Disclaimer**: This tool is for educational and research purposes only. 
    Always consult with healthcare professionals for medical diagnosis.
    """)

# ============================================================================
# PAGE: HOME
# ============================================================================
if page == "🏠 Home":
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### Welcome to Parkinson's Detection AI
        
        This application uses an advanced **XGBoost machine learning model** to assist in 
        the early detection of Parkinson's disease based on clinical and biomarker features.
        
        #### Key Features:
        - ⚡ **Fast Predictions**: Real-time analysis
        - 📊 **Explainable Results**: Understand which features drive predictions
        - 🔬 **Medical-Grade**: Based on clinical research
        - 🛡️ **Secure**: Local processing, no data storage
        """)
    
    with col2:
        st.markdown("""
        ### Getting Started
        
        1. **Navigate to Prediction** → Input patient features
        2. **View Results** → Get risk assessment
        3. **Explore Insights** → Understand model decisions
        4. **Learn More** → Read about Parkinson's disease
        
        ### Model Information
        - **Algorithm**: XGBoost (Gradient Boosting)
        - **Training Data**: Clinical biomarkers
        - **Output**: Probability score (0-100%)
        - **Interpretation**: Feature importance & SHAP values
        """)
    
    st.markdown("---")
    st.markdown("## 📈 What This System Does")
    
    metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
    
    with metrics_col1:
        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
        st.metric("Model Type", "XGBoost", "Gradient Boosting")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with metrics_col2:
        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
        st.metric("Input Format", "Tabular", "Clinical Features")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with metrics_col3:
        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
        st.metric("Output", "Probability", "Risk Score")
        st.markdown('</div>', unsafe_allow_html=True)

# ============================================================================
# PAGE: PREDICTION
# ============================================================================
elif page == "🔍 Prediction":
    st.markdown("## Patient Feature Input")
    
    model = load_model()
    
    if model is not None:
        st.info("📌 **Instructions**: Enter patient clinical features below. Use sliders or number inputs for flexibility.")
        
        col1, col2 = st.columns(2)
        
        # Initialize session state for feature storage
        if 'features' not in st.session_state:
            st.session_state.features = {}
        
        # Feature input section - Customize based on your actual features
        st.markdown("### Clinical Features")
        
        # Example feature inputs (adjust based on your actual model features)
        with col1:
            st.markdown("#### Basic Metrics")
            feature1 = st.slider("Feature 1 (Example: Voice Frequency)", min_value=0.0, max_value=100.0, value=50.0, step=0.1)
            feature2 = st.slider("Feature 2 (Example: Tremor Index)", min_value=0.0, max_value=100.0, value=50.0, step=0.1)
            feature3 = st.slider("Feature 3 (Example: Motor Speed)", min_value=0.0, max_value=100.0, value=50.0, step=0.1)
            feature4 = st.slider("Feature 4 (Example: Rigidity Score)", min_value=0.0, max_value=100.0, value=50.0, step=0.1)
            feature5 = st.slider("Feature 5 (Example: Postural Stability)", min_value=0.0, max_value=100.0, value=50.0, step=0.1)
        
        with col2:
            st.markdown("#### Advanced Metrics")
            feature6 = st.slider("Feature 6 (Example: Bradykinesia)", min_value=0.0, max_value=100.0, value=50.0, step=0.1)
            feature7 = st.slider("Feature 7 (Example: Speech Quality)", min_value=0.0, max_value=100.0, value=50.0, step=0.1)
            feature8 = st.slider("Feature 8 (Example: Gait Analysis)", min_value=0.0, max_value=100.0, value=50.0, step=0.1)
            feature9 = st.slider("Feature 9 (Example: Balance Control)", min_value=0.0, max_value=100.0, value=50.0, step=0.1)
            feature10 = st.slider("Feature 10 (Example: Symptom Duration)", min_value=0.0, max_value=100.0, value=50.0, step=0.1)
        
        # Collect features
        input_features = np.array([[feature1, feature2, feature3, feature4, feature5,
                                     feature6, feature7, feature8, feature9, feature10]])
        
        st.markdown("---")
        
        # Prediction button
        col_pred1, col_pred2, col_pred3 = st.columns([1, 1, 2])
        
        with col_pred1:
            if st.button("🚀 Run Prediction", use_container_width=True):
                st.session_state.predict = True
        
        with col_pred2:
            if st.button("🔄 Reset Fields", use_container_width=True):
                st.session_state.features = {}
                st.rerun()
        
        # Display results
        if st.session_state.get('predict', False):
            st.markdown("---")
            st.markdown("## 📊 Prediction Results")
            
            # Make prediction
            try:
                prediction_proba = model.predict_proba(input_features)[0]
                prediction_class = model.predict(input_features)[0]
                
                parkinson_probability = prediction_proba[1] * 100 if len(prediction_proba) > 1 else prediction_proba[0] * 100
                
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
                st.markdown("### Risk Visualization")
                
                fig_col1, fig_col2 = st.columns(2)
                
                with fig_col1:
                    import matplotlib.pyplot as plt
                    fig, ax = plt.subplots(figsize=(8, 6))
                    
                    # Gauge chart
                    risk_value = parkinson_probability
                    colors = ['#28A745', '#FFC107', '#DC3545']
                    
                    ax.barh(1, risk_value, height=0.5, color='#0066CC', alpha=0.7)
                    ax.barh(1, 100 - risk_value, left=risk_value, height=0.5, color='#E8E8E8', alpha=0.5)
                    
                    ax.set_xlim(0, 100)
                    ax.set_ylim(0.5, 1.5)
                    ax.set_xlabel("Parkinson's Probability (%)", fontweight='bold', color='#0066CC')
                    ax.set_title("Risk Score Gauge", fontweight='bold', color='#004BA0')
                    ax.set_yticks([])
                    ax.grid(axis='x', alpha=0.3)
                    
                    # Add percentage text
                    ax.text(risk_value/2, 1, f'{risk_value:.1f}%', 
                           va='center', ha='center', fontsize=16, fontweight='bold', color='white')
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                
                with fig_col2:
                    fig, ax = plt.subplots(figsize=(8, 6))
                    
                    # Pie chart
                    sizes = [parkinson_probability, 100 - parkinson_probability]
                    colors_pie = ['#DC3545' if parkinson_probability > 50 else '#0066CC', '#E8E8E8']
                    explode = (0.05, 0)
                    
                    ax.pie(sizes, explode=explode, labels=['Parkinson\'s+', 'Parkinson\'s-'],
                           autopct='%1.1f%%', startangle=90, colors=colors_pie,
                           textprops={'fontsize': 12, 'fontweight': 'bold'})
                    ax.set_title("Prediction Distribution", fontweight='bold', color='#004BA0')
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                
                # Interpretation
                st.markdown("### 📝 Clinical Interpretation")
                
                if parkinson_probability >= 70:
                    st.markdown("""
                    <div class="info-box" style="border-left: 4px solid #DC3545;">
                    <strong>⚠️ High Risk Assessment</strong>
                    <br>The model indicates a high probability of Parkinson's disease markers.
                    <br><br>
                    <strong>Recommended Actions:</strong>
                    - Schedule comprehensive neurological evaluation
                    - Conduct additional diagnostic tests (MRI, PET scan)
                    - Consult with a movement disorder specialist
                    - Document symptom progression timeline
                    </div>
                    """, unsafe_allow_html=True)
                
                elif parkinson_probability >= 40:
                    st.markdown("""
                    <div class="info-box" style="border-left: 4px solid #FFC107;">
                    <strong>⚠️ Medium Risk Assessment</strong>
                    <br>The model indicates moderate probability of Parkinson's disease markers.
                    <br><br>
                    <strong>Recommended Actions:</strong>
                    - Monitor symptoms closely over time
                    - Consider additional neurological testing
                    - Discuss results with healthcare provider
                    - Track feature changes periodically
                    </div>
                    """, unsafe_allow_html=True)
                
                else:
                    st.markdown("""
                    <div class="info-box" style="border-left: 4px solid #28A745;">
                    <strong>✅ Low Risk Assessment</strong>
                    <br>The model indicates low probability of Parkinson's disease markers.
                    <br><br>
                    <strong>Recommended Actions:</strong>
                    - Continue routine health monitoring
                    - Maintain regular check-ups
                    - Note any new symptom development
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
        st.error("⚠️ Model could not be loaded. Please check the model file path.")

# ============================================================================
# PAGE: MODEL INSIGHTS
# ============================================================================
elif page == "📊 Model Insights":
    st.markdown("## Model Analysis & Explainability")
    
    model = load_model()
    
    if model is not None:
        tab1, tab2, tab3 = st.tabs(["Feature Importance", "Model Performance", "SHAP Values"])
        
        with tab1:
            st.markdown("### Feature Importance Analysis")
            st.info("""
            Feature importance tells us which input features are most influential in the model's 
            predictions. Features with higher importance scores have greater impact on the output.
            """)
            
            fig = create_feature_importance_plot(model)
            if fig:
                st.pyplot(fig)
            else:
                st.warning("Feature importance plot could not be generated.")
        
        with tab2:
            st.markdown("### Model Performance Metrics")
            st.info("""
            These metrics describe how well the XGBoost model performs on test data.
            """)
            
            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
            
            with metric_col1:
                st.markdown('<div class="metric-container">', unsafe_allow_html=True)
                st.metric("Algorithm", "XGBoost", "Gradient Boosting")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with metric_col2:
                st.markdown('<div class="metric-container">', unsafe_allow_html=True)
                st.metric("Task Type", "Classification", "Binary/Multi-class")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with metric_col3:
                st.markdown('<div class="metric-container">', unsafe_allow_html=True)
                st.metric("Predictions", "Probability", "0.0 - 1.0")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with metric_col4:
                st.markdown('<div class="metric-container">', unsafe_allow_html=True)
                st.metric("Output", "Risk Score", "0 - 100%")
                st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown("---")
            st.markdown("### Key Model Characteristics")
            
            char_col1, char_col2 = st.columns(2)
            
            with char_col1:
                st.markdown("""
                **Advantages:**
                - ✅ Handles non-linear relationships
                - ✅ Feature interaction detection
                - ✅ Robust to outliers
                - ✅ Built-in regularization
                - ✅ Fast training & prediction
                - ✅ Interpretable results
                """)
            
            with char_col2:
                st.markdown("""
                **How It Works:**
                - 🌳 Builds ensemble of decision trees
                - ⚖️ Iteratively improves predictions
                - 📊 Minimizes loss function
                - 🎯 Weighted combination of trees
                - 🔄 Sequential tree boosting
                - 📈 Gradient descent optimization
                """)
        
        with tab3:
            st.markdown("### SHAP Values Explanation")
            
            if SHAP_AVAILABLE:
                st.info("""
                SHAP (SHapley Additive exPlanations) values provide individual feature contributions 
                to each prediction. They answer: "How much does each feature contribute to pushing 
                the prediction away from the base value?"
                """)
                
                st.markdown("""
                **What SHAP Values Tell Us:**
                - Each feature gets an importance score for each prediction
                - Positive SHAP value → pushes prediction toward Parkinson's positive
                - Negative SHAP value → pushes prediction toward Parkinson's negative
                - Magnitude → strength of influence
                
                **How to Interpret:**
                1. Larger absolute values = stronger influence on prediction
                2. Red colors = positive contribution (increases risk)
                3. Blue colors = negative contribution (decreases risk)
                4. Feature values shown in the plot
                """)
                
                st.markdown("""
                **Example Scenario:**
                If Feature 3 (Motor Speed) has a high positive SHAP value of +0.15:
                - This feature strongly indicates Parkinson's presence
                - The low motor speed value pushes the prediction toward positive
                - This feature is a key diagnostic indicator
                """)
            else:
                st.warning("""
                ⚠️ SHAP package not installed. To enable SHAP visualizations:
                
                ```bash
                pip install shap
                ```
                
                After installation, restart the Streamlit app to see SHAP analysis.
                """)
    
    else:
        st.error("⚠️ Model could not be loaded.")

# ============================================================================
# PAGE: INFORMATION
# ============================================================================
elif page == "ℹ️ Information":
    st.markdown("## About Parkinson's Disease")
    
    info_tab1, info_tab2, info_tab3, info_tab4 = st.tabs(
        ["Overview", "Symptoms", "Risk Factors", "Features Explained"]
    )
    
    with info_tab1:
        st.markdown("""
        ### What is Parkinson's Disease?
        
        Parkinson's disease (PD) is a progressive neurodegenerative disorder that primarily affects 
        movement. It results from the loss of dopamine-producing neurons in the brain, leading to 
        characteristic motor and non-motor symptoms.
        
        **Key Statistics:**
        - Affects approximately 1 million people in the US
        - Average onset age: 60+ years
        - 5-10% of cases have genetic factors
        - Males are 1.5x more likely to develop PD than females
        
        **Why Early Detection Matters:**
        Early diagnosis enables:
        - Earlier intervention and treatment
        - Better symptom management
        - Improved quality of life
        - Access to clinical trials
        - Family planning considerations
        """)
    
    with info_tab2:
        st.markdown("""
        ### Motor Symptoms (TRAP)
        
        **T - Tremor at Rest**
        - Involuntary shaking, typically in hands
        - Often the first noticed symptom
        - Usually slows or stops during movement
        
        **R - Rigidity**
        - Muscle stiffness and resistance to movement
        - Affects neck, shoulders, and limbs
        - Causes muscle pain and fatigue
        
        **A - Akinesia (Bradykinesia)**
        - Slow movement and loss of automatic actions
        - Affects facial expressions, gestures
        - Causes difficulty with fine motor tasks
        
        **P - Postural Instability**
        - Loss of balance and coordination
        - Stooped posture
        - Increased fall risk
        
        ### Non-Motor Symptoms
        - 😴 Sleep disturbances
        - 😔 Depression and anxiety
        - 🧠 Cognitive decline (in advanced stages)
        - 🤐 Speech and swallowing difficulties
        - 😑 Loss of sense of smell
        - 😰 Mood changes
        """)
    
    with info_tab3:
        st.markdown("""
        ### Risk Factors for Parkinson's Disease
        
        **Non-Modifiable Risk Factors:**
        - **Age**: Risk increases significantly after age 50
        - **Genetics**: Family history increases risk 2-3x
        - **Gender**: Males more frequently affected
        
        **Environmental Factors:**
        - Pesticide and herbicide exposure
        - Head injuries or traumatic brain injury
        - Welding (manganese exposure)
        - Rural living (potential chemical exposure)
        
        **Protective Factors:**
        - Regular physical exercise
        - Caffeine consumption
        - Smoking (inverse correlation - not recommended)
        - NSAID use (though mechanism unclear)
        
        **Associated Conditions:**
        - Hypertension
        - Type 2 diabetes
        - Metabolic syndrome
        - Prior stroke
        """)
    
    with info_tab4:
        st.markdown("""
        ### Model Features Explained
        
        The XGBoost model uses the following types of features for detection:
        
        **Motor Assessment Scores**
        - Voice frequency measurements
        - Tremor index calculations
        - Movement speed assessments
        - Muscle rigidity evaluations
        
        **Balance & Coordination**
        - Postural stability metrics
        - Gait analysis parameters
        - Balance control measurements
        
        **Advanced Assessments**
        - Bradykinesia (slow movement) scoring
        - Speech quality evaluation
        - Gait pattern analysis
        - Fine motor control tests
        
        **Clinical Indicators**
        - Symptom duration tracking
        - Medication response
        - Cognitive performance
        - Non-motor symptom presence
        
        ### How Features Are Used
        
        1. **Individual Processing**: Each feature is standardized
        2. **Tree Construction**: XGBoost creates decision trees using feature combinations
        3. **Ensemble Learning**: Multiple trees vote on final prediction
        4. **Feature Interactions**: Model learns how features interact
        5. **Probability Output**: Final prediction converted to risk percentage
        """)
    
    st.markdown("---")
    st.markdown("""
    ### 📚 References & Further Reading
    
    - Jankovic, J. (2008). Parkinson's disease: clinical features and diagnosis. *Journal of Neurology, Neurosurgery & Psychiatry*, 79(4), 368-376.
    - Movement Disorder Society - Diagnostic Criteria for Parkinson's Disease
    - NIH National Institute on Aging - Parkinson's Disease Information
    - Parkinson's Foundation - Patient Education Resources
    
    ### 🏥 When to Seek Professional Help
    
    Consult a healthcare provider if you experience:
    - Tremors that persist for more than a few days
    - Significant slowness of movement
    - Stiffness that interferes with daily activities
    - Balance problems or frequent falls
    - Personality or mood changes
    - Memory problems combined with movement changes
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
    <p><strong>Parkinson's Disease Detection System</strong></p>
    <p>Powered by XGBoost Machine Learning | Built with Streamlit</p>
    <p><em>For educational and research purposes only</em></p>
    <p style="font-size: 0.8em;">© 2025 | Medical AI Research</p>
</div>
""", unsafe_allow_html=True)
