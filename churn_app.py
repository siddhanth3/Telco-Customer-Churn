import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & AESTHETICS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Telco Customer Churn AI",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for "Exceptional" Look
st.markdown("""
<style>
    /* Gradient Background */
    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #1a1c24 100%);
        color: #ffffff;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #11141d;
        border-right: 1px solid #2d303e;
    }
    
    /* Headings */
    h1, h2, h3 {
        color: #00d4ff; /* Cyan accent */
        font-family: 'Inter', sans-serif;
        font-weight: 700;
    }
    
    /* Custom Cards (Metrics) */
    .metric-card {
        background-color: #1f232d;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #2d303e;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        text-align: center;
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        border-color: #00d4ff;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #00d4ff 0%, #005bea 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.6rem 1.2rem;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        opacity: 0.9;
        box-shadow: 0 0 15px rgba(0, 212, 255, 0.4);
    }
    
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. DATA LOADING & PROCESSING
# -----------------------------------------------------------------------------
@st.cache_data
def load_data():
    # Loading the clean dataset provided in context
    df = pd.read_csv("c:/Users/admin/Desktop/DATA ANALYST & SCIENCE/Telco Customer Churn/churn_clean.csv")
    
    # Ensure datatypes
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
    
    # Map Churn to integer if needed for display stats, but model needs mapping usually
    # Note: notebook showed mapping 'Yes'->1. We replicate that.
    if df['Churn'].dtype == 'object':
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
        
    return df

@st.cache_resource
def train_model(df):
    # Preprocessing
    # Identify categorical columns for One-Hot Encoding
    # Based on notebook: PaymentMethod, Contract, InternetService, etc. are important
    
    df_processed = df.copy()
    
    # Simple drop of ID if exists (usually 'customerID')
    if 'customerID' in df_processed.columns:
        df_processed = df_processed.drop('customerID', axis=1)
    
    # Get dummies
    df_encoded = pd.get_dummies(df_processed, drop_first=True)
    
    # X and y
    X = df_encoded.drop('Churn', axis=1)
    y = df_encoded['Churn']
    
    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Model: Random Forest (From notebook, it performed well ~0.86 ROC-AUC)
    # Adding class_weight='balanced' as churn is usually imbalanced
    model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced', max_depth=10)
    model.fit(X_train, y_train)
    
    # Evaluation metrics
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    acc = accuracy_score(y_test, y_pred)
    
    return model, X_train, auc, acc, X.columns

# Load and Train
try:
    df = load_data()
    model, X_train, auc_score, acc_score, feature_names = train_model(df)
except FileNotFoundError:
    st.error("Error: 'churn_clean.csv' not found within the directory. Please check file path.")
    st.stop()

# -----------------------------------------------------------------------------
# 3. SIDEBAR: CUSTOMER PROFILE
# -----------------------------------------------------------------------------
st.sidebar.header("👤 Customer Profile")
st.sidebar.markdown("Adjust parameters to predict churn risk.")

def user_input_features():
    # Numeric Inputs
    tenure = st.sidebar.slider("Tenure (Months)", 0, 72, 24)
    monthly_charges = st.sidebar.slider("Monthly Charges ($)", 18.0, 120.0, 70.0)
    total_charges = st.sidebar.number_input("Total Charges ($)", 0.0, 10000.0, tenure * monthly_charges)
    
    # Categorical Inputs
    contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    payment_method = st.sidebar.selectbox("Payment Method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    internet_service = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.sidebar.selectbox("Online Security", ["Yes", "No", "No internet service"])
    tech_support = st.sidebar.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    
    # Create a dict for the main important features that were one-hot encoded
    # We need to reconstruct the dataframe row exactly like X_train
    
    data = {
        'tenure': tenure,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges,
        # Default 0 for binaries, will set specific ones to 1 below
        'Contract_One year': 0,
        'Contract_Two year': 0,
        'PaymentMethod_Credit card (automatic)': 0,
        'PaymentMethod_Electronic check': 0,
        'PaymentMethod_Mailed check': 0,
        'InternetService_Fiber optic': 0,
        'InternetService_No': 0,
        'OnlineSecurity_No internet service': 0,
        'OnlineSecurity_Yes': 0,
        'TechSupport_No internet service': 0,
        'TechSupport_Yes': 0
        # Add other columns if your Random Forest expects them. 
        # For simplicity in this demo, we ensure the MOST important ones from the notebook are covered.
        # Ideally we'd map ALL. To prevent shape mismatch, we align with X_train columns.
    }
    
    # Set One-Hot values based on inputs
    if contract == "One year": data['Contract_One year'] = 1
    elif contract == "Two year": data['Contract_Two year'] = 1
    
    if payment_method == "Electronic check": data['PaymentMethod_Electronic check'] = 1
    elif payment_method == "Mailed check": data['PaymentMethod_Mailed check'] = 1
    elif payment_method == "Credit card (automatic)": data['PaymentMethod_Credit card (automatic)'] = 1
    
    if internet_service == "Fiber optic": data['InternetService_Fiber optic'] = 1
    elif internet_service == "No": data['InternetService_No'] = 1
    
    if online_security == "Yes": data['OnlineSecurity_Yes'] = 1
    elif online_security == "No internet service": data['OnlineSecurity_No internet service'] = 1
    
    if tech_support == "Yes": data['TechSupport_Yes'] = 1
    elif tech_support == "No internet service": data['TechSupport_No internet service'] = 1
    
    return data

input_data = user_input_features()

# Convert input dict to DataFrame and align with model features
input_df = pd.DataFrame([input_data])
# Add missing columns with 0
for col in feature_names:
    if col not in input_df.columns:
        input_df[col] = 0
# Reorder
input_df = input_df[feature_names]

# -----------------------------------------------------------------------------
# 4. MAIN DASHBOARD
# -----------------------------------------------------------------------------

# Title Section
col1, col2 = st.columns([3, 1])
with col1:
    st.markdown("<h1>🚀 Exceptional Churn AI</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 1.2rem; opacity: 0.8;'>Advanced Customer Retention Analytics powered by Random Forest</p>", unsafe_allow_html=True)
with col2:
    # Model Status Badge
    st.markdown(f"""
    <div style="text-align: right; padding: 10px;">
        <span style="background-color: #1f2a24; color: #00ff7f; padding: 5px 10px; border-radius: 15px; border: 1px solid #00ff7f; font-size: 0.8rem;">
            ● Model Active (AUC: {auc_score:.2f})
        </span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Prediction
prediction = model.predict(input_df)[0]
prediction_prob = model.predict_proba(input_df)[0][1]

# Display Prediction with High Impact Graphics
col_pred1, col_pred2 = st.columns([1, 2])

with col_pred1:
    st.markdown("### 🔮 Churn Risk Assessment")
    
    # Gauge Chart using Plotly
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = prediction_prob * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Probability", 'font': {'size': 24, 'color': "white"}},
        number = {'suffix': "%", 'font': {'color': "white"}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "white"},
            'bar': {'color': "#00d4ff"},
            'bgcolor': "rgba(0,0,0,0)",
            'borderwidth': 2,
            'bordercolor': "#333",
            'steps': [
                {'range': [0, 50], 'color': 'rgba(0, 255, 127, 0.3)'},
                {'range': [50, 80], 'color': 'rgba(255, 200, 0, 0.3)'},
                {'range': [80, 100], 'color': 'rgba(255, 0, 80, 0.3)'}],
        }))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': 'white'},
        height=300,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)
    
    if prediction == 1:
        st.error("⚠️ **High Risk of Churn**")
        st.markdown("This customer is likely to leave soon. Immediate retention action recommended.")
    else:
        st.success("✅ **Low Risk of Churn**")
        st.markdown("This customer looks stable. Keep maintaining the relationship.")

with col_pred2:
    st.markdown("### 🧠 Logic Explainability (SHAP)")
    st.markdown("Why did the AI make this decision? Below are the features pushing the risk UP (Red) or DOWN (Blue).")
    
    # Compute SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_df)
    
    # Force Plot
    # Note: shap.force_plot javascript doesn't render easily in pure Streamlit without streamlit-shap.
    # We'll use a matplotlib summary plot for single observation or a bar plot of top contributors.
    
    # Extract SHAP values for class 1 (Churn)
    # Handle different SHAP output formats (list of arrays vs single array)
    if isinstance(shap_values, list):
        # Case: List of [class_0, class_1]
        vals = shap_values[1][0]
    else:
        # Case: 3D array (samples, features, classes) or 2D array (samples, features)
        if len(shap_values.shape) == 3:
            vals = shap_values[0, :, 1]
        elif len(shap_values.shape) == 2:
            vals = shap_values[0]
        else:
            vals = shap_values[0]
    feature_importance = pd.DataFrame(list(zip(feature_names, vals)), columns=['Feature', 'SHAP Value'])
    feature_importance['Abs_SHAP'] = feature_importance['SHAP Value'].abs()
    feature_importance = feature_importance.sort_values(by='Abs_SHAP', ascending=False).head(10)
    
    # Custom Bar Plot
    fig_shap, ax = plt.subplots(figsize=(10, 5))
    fig_shap.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#0e1117')
    
    # Colors based on value
    colors = ['#ff0050' if x > 0 else '#00d4ff' for x in feature_importance['SHAP Value']]
    
    sns.barplot(x='SHAP Value', y='Feature', data=feature_importance, palette=colors, ax=ax)
    
    # Styling
    ax.set_xlabel("Impact on Churn (SHAP)", color='white')
    ax.set_ylabel("", color='white')
    ax.tick_params(axis='x', colors='white')
    ax.tick_params(axis='y', colors='white')
    ax.spines['bottom'].set_color('white')
    ax.spines['left'].set_color('white') 
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    st.pyplot(fig_shap)

# -----------------------------------------------------------------------------
# 5. DATA INSIGHTS
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown("### 📊 Dataset Exploration")

col_d1, col_d2 = st.columns(2)

with col_d1:
    st.markdown("**Churn Distribution**")
    fig_pie = go.Figure(data=[go.Pie(labels=['Retained', 'Churned'], 
                                     values=df['Churn'].value_counts(),
                                     hole=.6,
                                     marker=dict(colors=['#005bea', '#ff0050']))])
    fig_pie.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={'color': 'white'}, height=300)
    st.plotly_chart(fig_pie, use_container_width=True)

with col_d2:
    st.markdown("**Top Churn Drivers (Global)**")
    # Global feature importance from Random Forest
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:5]
    top_features = [feature_names[i] for i in indices]
    top_scores = importances[indices]
    
    fig_feat = go.Figure(go.Bar(
        x=top_scores,
        y=top_features,
        orientation='h',
        marker=dict(color='#00d4ff')
    ))
    fig_feat.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', 
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': 'white'},
        height=300,
        yaxis=dict(autorange="reversed")
    )
    st.plotly_chart(fig_feat, use_container_width=True)

st.markdown("---")
st.markdown("<div style='text-align: center; opacity: 0.6; font-size: 0.8rem;'>Built with ❤️ & Streamlit | Exceptional Churn Model</div>", unsafe_allow_html=True)
