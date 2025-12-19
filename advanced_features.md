# 🚀 Advanced XGBoost Features - Code Snippets

This file contains code examples for advanced features you can add to your Parkinson's detection app.

---

## 1. SHAP Values Integration

### Full SHAP Implementation

```python
import shap
import matplotlib.pyplot as plt

def display_shap_analysis(model, X_sample, feature_names=None):
    """
    Display SHAP values for a single prediction
    
    Parameters:
    - model: Trained XGBoost model
    - X_sample: Single prediction sample
    - feature_names: List of feature names
    """
    
    # Create SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    # Force plot - shows individual prediction
    st.markdown("### SHAP Force Plot")
    st.info("Shows how each feature pushes the prediction from the base value.")
    
    # Display base value and prediction
    base_value = explainer.expected_value
    prediction_value = base_value + shap_values[0].sum()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Base Value", f"{base_value:.4f}")
    with col2:
        st.metric("SHAP Sum", f"{shap_values[0].sum():.4f}")
    with col3:
        st.metric("Final Prediction", f"{prediction_value:.4f}")
    
    # Create feature contribution table
    feature_contrib = pd.DataFrame({
        'Feature': feature_names if feature_names else [f'Feature {i}' for i in range(len(shap_values[0]))],
        'SHAP Value': shap_values[0],
        'Abs SHAP': np.abs(shap_values[0])
    }).sort_values('Abs SHAP', ascending=False)
    
    st.dataframe(feature_contrib.head(10))
    
    # Waterfall plot
    fig = plt.figure(figsize=(10, 6))
    shap.plots._waterfall.waterfall_legacy(base_value, shap_values[0], feature_names)
    st.pyplot(fig)
    
    return feature_contrib

# Add to Prediction page:
if st.session_state.get('predict', False) and SHAP_AVAILABLE:
    with st.expander("📊 Detailed SHAP Analysis"):
        feature_contrib = display_shap_analysis(
            model, 
            input_features, 
            feature_names=['Feature 1', 'Feature 2', ...]
        )
```

### SHAP Summary Plot (Global)

```python
def display_global_shap(model, X_train):
    """Display global SHAP summary plot"""
    
    st.markdown("### Global Feature Importance (SHAP)")
    st.info("Average absolute SHAP values across all samples - shows overall feature impact")
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_train)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X_train, plot_type="bar", show=False)
    st.pyplot(fig)

# Add to Model Insights page
if SHAP_AVAILABLE:
    with tab3:
        display_global_shap(model, X_train)
```

---

## 2. Model Performance Metrics

### Comprehensive Performance Dashboard

```python
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, 
    precision_recall_curve, f1_score,
    accuracy_score, precision_score, recall_score
)

def display_model_performance(model, X_test, y_test):
    """Display comprehensive model performance metrics"""
    
    # Get predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    st.markdown("### Classification Metrics")
    
    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    
    with metric_col1:
        accuracy = accuracy_score(y_test, y_pred)
        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
        st.metric("Accuracy", f"{accuracy:.3f}", "Overall correctness")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with metric_col2:
        precision = precision_score(y_test, y_pred)
        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
        st.metric("Precision", f"{precision:.3f}", "True positives / Predicted positive")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with metric_col3:
        recall = recall_score(y_test, y_pred)
        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
        st.metric("Recall", f"{recall:.3f}", "True positives / Actual positive")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with metric_col4:
        f1 = f1_score(y_test, y_pred)
        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
        st.metric("F1-Score", f"{f1:.3f}", "Harmonic mean of precision & recall")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Confusion Matrix
    st.markdown("### Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    
    cm_df = pd.DataFrame(
        cm, 
        columns=['Predicted Negative', 'Predicted Positive'],
        index=['Actual Negative', 'Actual Positive']
    )
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)
    st.pyplot(fig)
    
    # ROC Curve
    st.markdown("### ROC Curve")
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='#0066CC', lw=2, label=f'XGBoost (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random Classifier')
    ax.set_xlabel('False Positive Rate', fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontweight='bold')
    ax.set_title('ROC Curve', fontweight='bold', color='#004BA0')
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    
    # Precision-Recall Curve
    st.markdown("### Precision-Recall Curve")
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_pred_proba)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall_vals, precision_vals, color='#0066CC', lw=2, label='XGBoost')
    ax.set_xlabel('Recall', fontweight='bold')
    ax.set_ylabel('Precision', fontweight='bold')
    ax.set_title('Precision-Recall Curve', fontweight='bold', color='#004BA0')
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)
```

---

## 3. Cross-Validation Analysis

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score

def display_cross_validation(model, X, y, cv_folds=5):
    """Display cross-validation results"""
    
    st.markdown("### Cross-Validation Performance")
    
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # Accuracy scores
    accuracy_scores = cross_val_score(model, X, y, cv=skf, scoring='accuracy')
    # ROC-AUC scores
    roc_scores = cross_val_score(model, X, y, cv=skf, scoring='roc_auc')
    # Precision scores
    precision_scores = cross_val_score(model, X, y, cv=skf, scoring='precision')
    # Recall scores
    recall_scores = cross_val_score(model, X, y, cv=skf, scoring='recall')
    
    # Display results
    cv_col1, cv_col2, cv_col3, cv_col4 = st.columns(4)
    
    with cv_col1:
        st.metric(
            "Mean Accuracy",
            f"{accuracy_scores.mean():.3f}",
            f"±{accuracy_scores.std():.3f}"
        )
    
    with cv_col2:
        st.metric(
            "Mean ROC-AUC",
            f"{roc_scores.mean():.3f}",
            f"±{roc_scores.std():.3f}"
        )
    
    with cv_col3:
        st.metric(
            "Mean Precision",
            f"{precision_scores.mean():.3f}",
            f"±{precision_scores.std():.3f}"
        )
    
    with cv_col4:
        st.metric(
            "Mean Recall",
            f"{recall_scores.mean():.3f}",
            f"±{recall_scores.std():.3f}"
        )
    
    # Fold-wise comparison
    cv_results = pd.DataFrame({
        'Fold': range(1, cv_folds + 1),
        'Accuracy': accuracy_scores,
        'ROC-AUC': roc_scores,
        'Precision': precision_scores,
        'Recall': recall_scores
    })
    
    st.dataframe(cv_results)
    
    # Visualization
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(cv_folds)
    width = 0.2
    
    ax.bar(x - 1.5*width, accuracy_scores, width, label='Accuracy', color='#0066CC')
    ax.bar(x - 0.5*width, roc_scores, width, label='ROC-AUC', color='#0080FF')
    ax.bar(x + 0.5*width, precision_scores, width, label='Precision', color='#004BA0')
    ax.bar(x + 1.5*width, recall_scores, width, label='Recall', color='#E6F0FF')
    
    ax.set_xlabel('Fold', fontweight='bold')
    ax.set_ylabel('Score', fontweight='bold')
    ax.set_title(f'{cv_folds}-Fold Cross-Validation Results', fontweight='bold', color='#004BA0')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Fold {i+1}' for i in range(cv_folds)])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    st.pyplot(fig)
    
    return cv_results
```

---

## 4. Feature Correlation Analysis

```python
import seaborn as sns

def display_feature_correlation(X_train):
    """Display feature correlation heatmap"""
    
    st.markdown("### Feature Correlation Analysis")
    
    # Calculate correlation
    corr_matrix = X_train.corr()
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr_matrix, 
                annot=True, 
                fmt='.2f', 
                cmap='coolwarm', 
                center=0, 
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": 0.8},
                ax=ax)
    
    ax.set_title('Feature Correlation Matrix', fontweight='bold', fontsize=14)
    plt.tight_layout()
    st.pyplot(fig)
    
    # Find highly correlated features
    st.markdown("### Highly Correlated Feature Pairs")
    
    corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) > 0.7:
                corr_pairs.append({
                    'Feature 1': corr_matrix.columns[i],
                    'Feature 2': corr_matrix.columns[j],
                    'Correlation': corr_matrix.iloc[i, j]
                })
    
    if corr_pairs:
        corr_df = pd.DataFrame(corr_pairs).sort_values('Correlation', 
                                                        key=abs, 
                                                        ascending=False)
        st.dataframe(corr_df)
    else:
        st.info("No feature pairs with correlation > 0.7")
```

---

## 5. Model Calibration

```python
from sklearn.calibration import calibration_curve

def display_calibration_plot(model, X_test, y_test):
    """Display model calibration plot"""
    
    st.markdown("### Model Calibration")
    st.info("""
    A calibrated model provides probability predictions that match actual frequencies.
    For example, 80% predicted probability should match ~80% actual positive rate.
    """)
    
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    prob_true, prob_pred = calibration_curve(y_test, y_pred_proba, n_bins=10)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Calibration curve
    ax.plot(prob_pred, prob_true, 's-', lw=2, color='#0066CC', label='XGBoost')
    # Perfect calibration
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Perfect Calibration')
    
    ax.set_xlabel('Mean Predicted Probability', fontweight='bold')
    ax.set_ylabel('Fraction of Positives', fontweight='bold')
    ax.set_title('Calibration Plot', fontweight='bold', color='#004BA0')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    st.pyplot(fig)
```

---

## 6. Learning Curve Analysis

```python
from sklearn.model_selection import learning_curve

def display_learning_curves(model, X, y):
    """Display learning curves to diagnose overfitting/underfitting"""
    
    st.markdown("### Learning Curves")
    st.info("""
    Learning curves show how model performance changes with training data size.
    - Converging curves: Good fit
    - Large gap: Overfitting
    - Both low: Underfitting
    """)
    
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y,
        cv=5,
        scoring='roc_auc',
        train_sizes=np.linspace(0.1, 1.0, 10),
        n_jobs=-1
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(train_sizes, train_mean, 'o-', color='#0066CC', label='Training score')
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2, color='#0066CC')
    ax.plot(train_sizes, val_mean, 's-', color='#DC3545', label='Validation score')
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.2, color='#DC3545')
    
    ax.set_xlabel('Training Set Size', fontweight='bold')
    ax.set_ylabel('ROC-AUC Score', fontweight='bold')
    ax.set_title('Learning Curves', fontweight='bold', color='#004BA0')
    ax.legend()
    ax.grid(alpha=0.3)
    
    st.pyplot(fig)
```

---

## 7. Feature Selection Analysis

```python
from sklearn.feature_selection import mutual_info_classif

def display_feature_selection(model, X, y, feature_names=None):
    """Show feature importance using multiple methods"""
    
    st.markdown("### Feature Selection Analysis")
    
    # XGBoost feature importance
    xgb_importance = model.feature_importances_
    
    # Mutual information
    mi_scores = mutual_info_classif(X, y)
    
    # Create comparison dataframe
    importance_df = pd.DataFrame({
        'Feature': feature_names if feature_names else [f'Feature {i}' for i in range(len(xgb_importance))],
        'XGBoost': xgb_importance,
        'Mutual Information': mi_scores
    }).sort_values('XGBoost', ascending=False)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(importance_df['Feature'][:10], importance_df['XGBoost'][:10], color='#0066CC')
        ax.set_xlabel('XGBoost Importance', fontweight='bold')
        ax.set_title('Top 10 - XGBoost Importance', fontweight='bold', color='#004BA0')
        ax.invert_yaxis()
        st.pyplot(fig)
    
    with col2:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(importance_df['Feature'][:10], importance_df['Mutual Information'][:10], color='#0080FF')
        ax.set_xlabel('Mutual Information Score', fontweight='bold')
        ax.set_title('Top 10 - Mutual Information', fontweight='bold', color='#004BA0')
        ax.invert_yaxis()
        st.pyplot(fig)
    
    st.dataframe(importance_df.head(15))
```

---

## 8. Error Analysis

```python
def display_error_analysis(model, X_test, y_test, feature_names=None):
    """Analyze misclassifications"""
    
    st.markdown("### Error Analysis")
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Identify errors
    errors = y_pred != y_test
    
    if errors.sum() == 0:
        st.success("✅ Perfect predictions - no errors!")
        return
    
    # Error breakdown
    col1, col2, col3 = st.columns(3)
    
    false_positives = ((y_pred == 1) & (y_test == 0)).sum()
    false_negatives = ((y_pred == 0) & (y_test == 1)).sum()
    
    with col1:
        st.metric("Total Errors", errors.sum())
    with col2:
        st.metric("False Positives", false_positives, "Predicted + but actually -")
    with col3:
        st.metric("False Negatives", false_negatives, "Predicted - but actually +")
    
    # Error statistics
    st.markdown("### Confidence on Errors")
    error_probs = y_pred_proba[errors]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(error_probs, bins=20, color='#DC3545', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Predicted Probability on Errors', fontweight='bold')
    ax.set_ylabel('Frequency', fontweight='bold')
    ax.set_title('Distribution of Predicted Probabilities for Misclassified Samples', fontweight='bold', color='#004BA0')
    ax.axvline(error_probs.mean(), color='black', linestyle='--', linewidth=2, label=f'Mean: {error_probs.mean():.3f}')
    ax.legend()
    st.pyplot(fig)
```

---

## 9. Feature Partial Dependence

```python
from sklearn.inspection import partial_dependence

def display_partial_dependence(model, X, feature_idx, feature_name):
    """Show how predictions change with a specific feature"""
    
    st.markdown(f"### Partial Dependence: {feature_name}")
    st.info("""
    Shows the marginal effect of a feature on predictions, 
    holding other features constant at their average values.
    """)
    
    pd_result = partial_dependence(model, X, [feature_idx], percentiles=(0.05, 0.95), grid_resolution=50)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(pd_result['grid_values'][0], pd_result['average'][0], lw=2, color='#0066CC')
    ax.fill_between(pd_result['grid_values'][0], 
                    pd_result['average'][0] - 0.05, 
                    pd_result['average'][0] + 0.05, 
                    alpha=0.2, color='#0066CC')
    
    ax.set_xlabel(f'{feature_name} Value', fontweight='bold')
    ax.set_ylabel('Partial Dependence', fontweight='bold')
    ax.set_title(f'Partial Dependence: {feature_name}', fontweight='bold', color='#004BA0')
    ax.grid(alpha=0.3)
    st.pyplot(fig)
```

---

## 10. Model Comparison Framework

```python
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

def compare_models(X_train, X_test, y_train, y_test):
    """Compare XGBoost with other models"""
    
    st.markdown("### Model Comparison")
    
    models = {
        'XGBoost': XGBClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        
        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)
        
        results[name] = {
            'Train Accuracy': train_score,
            'Test Accuracy': test_score,
            'Overfit Gap': train_score - test_score
        }
    
    results_df = pd.DataFrame(results).T
    st.dataframe(results_df)
    
    # Visualization
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(results))
    width = 0.35
    
    train_scores = [results[m]['Train Accuracy'] for m in results.keys()]
    test_scores = [results[m]['Test Accuracy'] for m in results.keys()]
    
    ax.bar(x - width/2, train_scores, width, label='Train Accuracy', color='#0066CC')
    ax.bar(x + width/2, test_scores, width, label='Test Accuracy', color='#DC3545')
    
    ax.set_ylabel('Accuracy', fontweight='bold')
    ax.set_title('Model Comparison', fontweight='bold', color='#004BA0')
    ax.set_xticks(x)
    ax.set_xticklabels(results.keys())
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1])
    
    st.pyplot(fig)
```

---

## How to Use These Snippets

1. **Copy the relevant function** to your `parkinsons_app.py`
2. **Add dependencies** at the top if needed
3. **Call the function** in the appropriate page section
4. **Customize parameters** for your specific data

**Example Integration:**

```python
# In Model Insights page, Model Performance tab
if st.session_state.get('model_loaded'):
    model = load_model()
    X_test = ...  # Your test data
    y_test = ...  # Your test labels
    
    display_model_performance(model, X_test, y_test)
    display_calibration_plot(model, X_test, y_test)
    cv_results = display_cross_validation(model, X_test, y_test)
```

---

**Last Updated**: December 2025
**Status**: Ready to Use
