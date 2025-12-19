# 🧠 Parkinson's Disease Detection System - Streamlit App

A modern, professional web application for Parkinson's disease detection using XGBoost machine learning with explainable AI features.

## 📋 Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Model Integration](#model-integration)
- [App Structure](#app-structure)
- [XGBoost Features & Enhancements](#xgboost-features--enhancements)
- [UI/UX Design](#uiux-design)
- [Pages Explained](#pages-explained)
- [Customization](#customization)
- [Disclaimer](#disclaimer)

---

## ✨ Features

### Core Features
- **Modern UI with Blue Accents**: Professional gradient designs with consistent color scheme
- **XGBoost Model Integration**: Fast, accurate predictions with feature importance
- **Real-time Predictions**: Instant risk assessment with probability scores
- **Explainable AI**: Feature importance and SHAP values for model transparency
- **Multi-Page Design**: Organized navigation (Home, Prediction, Insights, Information)
- **Responsive Layout**: Works on desktop, tablet, and mobile devices
- **Interactive Visualizations**: Charts, gauges, and pie charts for better understanding

### Advanced XGBoost Features

The app leverages XGBoost's capabilities in multiple ways:

#### 1. **Feature Importance Analysis**
- Top 15 most influential features visualization
- Shows which clinical indicators matter most for prediction
- Bar chart with gradient coloring
- Helps identify key diagnostic markers

#### 2. **Prediction Probabilities**
- Binary classification output (Parkinson's+ vs Parkinson's-)
- Probability scores (0-100%)
- Confidence metrics
- Risk categorization (Low/Medium/High)

#### 3. **SHAP Values (Optional)**
- SHapley Additive exPlanations for individual predictions
- Shows contribution of each feature to specific predictions
- Waterfall plots showing feature impacts
- Summary plots for global model behavior
- Install with: `pip install shap`

#### 4. **Model Interpretation**
- Clinical interpretation of results
- Actionable recommendations based on risk level
- Feature interaction understanding
- Decision transparency

#### 5. **Risk Stratification**
- 🔴 **High Risk** (≥70%): Strong Parkinson's indicators
- 🟡 **Medium Risk** (40-70%): Moderate indicators
- 🟢 **Low Risk** (<40%): Low probability indicators

#### 6. **Ensemble Learning Benefits**
- Combines multiple decision trees
- Captures non-linear relationships
- Handles feature interactions automatically
- Robust to outliers in data

---

## 🚀 Installation

### Prerequisites
- Python 3.8+
- pip (Python package manager)

### Step 1: Install Required Packages

```bash
pip install streamlit pandas numpy scikit-learn xgboost matplotlib seaborn
```

### Step 2: Optional - For SHAP Analysis

```bash
pip install shap
```

### Step 3: Create Project Structure

```
parkinson-detection/
├── parkinsons_app.py
├── your_model.pkl          # Your XGBoost model file
├── requirements.txt
└── README.md
```

### Step 4: Save requirements.txt

```
streamlit>=1.28.0
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.3.0
xgboost>=2.0.0
matplotlib>=3.7.0
seaborn>=0.13.0
shap>=0.43.0
```

Install with:
```bash
pip install -r requirements.txt
```

---

## ⚡ Quick Start

### 1. **Update Model Path**

Open `parkinsons_app.py` and find this line (around line 55):

```python
def load_model():
    """Load the trained XGBoost model from pickle file"""
    model_path = ""  # ← REPLACE WITH YOUR PICKLE FILE PATH
```

Replace with your actual model path:

```python
model_path = "path/to/your/model.pkl"
```

Or absolute path:

```python
model_path = "/Users/username/projects/parkinson_model.pkl"
```

### 2. **Run the App**

```bash
streamlit run parkinsons_app.py
```

The app will open in your default browser at `http://localhost:8501`

### 3. **Navigate the App**

- **Home Page**: Overview and getting started
- **Prediction Page**: Input patient features and get risk assessment
- **Model Insights**: Feature importance and model performance
- **Information**: Educational content about Parkinson's disease

---

## 🔧 Model Integration

### Preparing Your XGBoost Model

Your pickle file should contain a trained XGBoost model:

```python
import pickle
import xgboost as xgb

# Train your model
model = xgb.XGBClassifier(...)
model.fit(X_train, y_train)

# Save as pickle
with open('parkinsons_model.pkl', 'wb') as f:
    pickle.dump(model, f)
```

### Expected Model Properties

The app expects:
- **Type**: `xgboost.XGBClassifier` (binary classification)
- **Method**: `predict_proba()` returns class probabilities
- **Method**: `predict()` returns class labels
- **Optional**: `feature_importances_` for visualization
- **Optional**: `feature_names_in_` for feature labels

---

## 📊 App Structure

```
┌─────────────────────────────────────────┐
│  Parkinson's Disease Detection System   │
├─────────────────────────────────────────┤
│                                         │
│  SIDEBAR NAVIGATION                     │
│  - 🏠 Home                             │
│  - 🔍 Prediction                       │
│  - 📊 Model Insights                   │
│  - ℹ️  Information                      │
│                                         │
├─────────────────────────────────────────┤
│                                         │
│  MAIN CONTENT AREA (Page-Specific)     │
│  - Dynamic layout based on selection   │
│  - Responsive columns and containers   │
│  - Interactive visualizations          │
│                                         │
└─────────────────────────────────────────┘
```

---

## 🤖 XGBoost Features & Enhancements

### What You Can Add to the Prediction Page

The current app has 10 example feature inputs. Customize based on your model:

```python
# Example: Add more features
feature11 = st.slider("Feature 11 (Custom Name)", min_value=0.0, max_value=100.0, value=50.0)
feature12 = st.slider("Feature 12 (Custom Name)", min_value=0.0, max_value=100.0, value=50.0)

# Add to input array
input_features = np.array([[feature1, feature2, ..., feature12]])
```

### Advanced XGBoost Insights to Add

#### 1. **SHAP Force Plot** (requires SHAP)
```python
# Show force plot for individual prediction
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(input_features)
shap.force_plot(explainer.expected_value, shap_values[0], input_features[0])
```

#### 2. **Feature Dependence Plot**
```python
# Show relationship between feature and prediction
shap.dependence_plot("feature_name", shap_values[:, feature_index], X_test)
```

#### 3. **Decision Plot**
```python
# Show decision path through trees
shap.decision_plot(explainer.expected_value, shap_values, X_test)
```

#### 4. **Cross-Validation Results**
```python
# Add model performance metrics
from sklearn.model_selection import cross_val_score
cv_scores = cross_val_score(model, X, y, cv=5, scoring='roc_auc')
st.metric("Cross-Val AUC", f"{cv_scores.mean():.3f}", f"±{cv_scores.std():.3f}")
```

#### 5. **Confusion Matrix**
```python
# Show model performance on test data
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, model.predict(X_test))
st.write(pd.DataFrame(cm, columns=['Negative', 'Positive'], 
                     index=['Negative', 'Positive']))
```

#### 6. **ROC Curve**
```python
# Visualize model discrimination ability
from sklearn.metrics import roc_curve, auc
fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
roc_auc = auc(fpr, tpr)
st.plot(fpr, tpr, label=f'ROC (AUC={roc_auc:.2f})')
```

#### 7. **Precision-Recall Curve**
```python
# For imbalanced classification
from sklearn.metrics import precision_recall_curve
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
st.plot(recall, precision)
```

#### 8. **Model Comparison**
```python
# Compare XGBoost with other models
models = {
    'XGBoost': xgb_scores,
    'Random Forest': rf_scores,
    'Logistic Regression': lr_scores
}
st.bar_chart(pd.DataFrame(models))
```

#### 9. **Feature Correlation Analysis**
```python
# Show feature relationships
import seaborn as sns
corr = X_train.corr()
sns.heatmap(corr, cmap='coolwarm', center=0)
st.pyplot()
```

#### 10. **Prediction Calibration Plot**
```python
# Check if probabilities match actual outcomes
from sklearn.calibration import calibration_curve
prob_true, prob_pred = calibration_curve(y_test, y_pred_proba)
st.plot(prob_pred, prob_true, label='XGBoost')
```

---

## 🎨 UI/UX Design

### Color Scheme

**Blue Accents (Professional Medical Theme)**
- Primary Blue: `#0066CC`
- Secondary Blue: `#004BA0`
- Light Blue: `#E6F0FF`
- Accent Blue: `#0080FF`

**Risk Indicators**
- High Risk: Red (`#DC3545`)
- Medium Risk: Orange (`#FFC107`)
- Low Risk: Green (`#28A745`)

### Design Elements

1. **Gradient Backgrounds**: Modern linear gradients
2. **Rounded Corners**: Smooth 8-12px border radius
3. **Hover Effects**: Interactive buttons with transform
4. **Shadow Effects**: Subtle elevation
5. **Icons & Emojis**: Visual hierarchy
6. **Responsive Layout**: Flexible columns and containers

### Customization Examples

Change primary color:
```css
--primary-blue: #007AFF;  /* iOS Blue */
--secondary-blue: #0051D5; /* Darker variant */
```

Modify button style:
```python
st.markdown("""
.stButton > button {
    background: linear-gradient(135deg, #007AFF, #0051D5);
    ...
}
""", unsafe_allow_html=True)
```

---

## 📄 Pages Explained

### 🏠 Home Page
- Welcome message
- Feature overview
- Quick start guide
- Model information cards
- Visual introduction to capabilities

### 🔍 Prediction Page
- Clinical feature input sliders
- Interactive input controls
- Run Prediction button
- Results visualization
  - Risk score gauge
  - Probability distribution pie chart
  - Clinical interpretation
  - Actionable recommendations
- Disclaimer section

### 📊 Model Insights Page
- **Feature Importance Tab**: Top 15 features bar chart
- **Model Performance Tab**: Algorithm specifications, XGBoost characteristics
- **SHAP Values Tab**: Explainability information, interpretation guide

### ℹ️ Information Page
- **Overview**: What is Parkinson's disease
- **Symptoms**: TRAP framework (Tremor, Rigidity, Akinesia, Postural instability)
- **Risk Factors**: Modifiable and non-modifiable factors
- **Features Explained**: Model feature descriptions and how they're used

---

## ⚙️ Customization

### Customize Feature Names

Edit the prediction page section:

```python
st.markdown("#### Clinical Features")
feature1 = st.slider("Your Feature Name Here", min_value=0.0, max_value=100.0)
```

### Customize Risk Thresholds

Change risk category thresholds:

```python
def get_risk_category(probability):
    if probability >= 0.75:  # Changed from 0.70
        return "🔴 High Risk", "risk-high"
    elif probability >= 0.45:  # Changed from 0.40
        return "🟡 Medium Risk", "risk-medium"
    else:
        return "🟢 Low Risk", "risk-low"
```

### Add Custom Pages

```python
if page == "🆕 New Page":
    st.markdown("## New Page Content")
    # Your content here
```

### Modify Styling

Edit the `<style>` section in the markdown to change:
- Colors
- Fonts
- Spacing
- Border radius
- Shadows
- Hover effects

---

## ⚕️ Disclaimer

**IMPORTANT**: This application is for educational and research purposes only. 

- ❌ NOT a medical device
- ❌ NOT a substitute for professional medical diagnosis
- ❌ NOT intended for clinical decision-making
- ✅ For research and learning purposes only
- ✅ Always consult qualified healthcare professionals

Users must seek professional medical evaluation for actual diagnosis.

---

## 📚 References

- XGBoost Documentation: https://xgboost.readthedocs.io/
- SHAP Documentation: https://shap.readthedocs.io/
- Streamlit Documentation: https://docs.streamlit.io/
- Parkinson's Disease Research: Medical literature and clinical guidelines

---

## 🆘 Troubleshooting

### "ModuleNotFoundError: No module named 'streamlit'"
```bash
pip install streamlit
```

### "Model file not found"
- Check file path in `load_model()` function
- Use absolute paths or relative paths from app directory
- Ensure pickle file exists

### "SHAP features not available"
```bash
pip install shap
```

### App runs slowly
- Reduce data size
- Cache model loading with `@st.cache_resource`
- Optimize visualizations

---

## 📞 Support

For issues or questions:
1. Check the app's built-in documentation
2. Review Streamlit documentation
3. Consult XGBoost documentation
4. Check SHAP documentation

---

**Created**: December 2025
**Version**: 1.0
**Status**: Production Ready
