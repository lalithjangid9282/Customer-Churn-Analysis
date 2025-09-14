import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Fix: Added a proper icon string
st.set_page_config(page_title="Customer Churn Predictor", page_icon="📈", layout="wide")

@st.cache_resource
def load_model():
    # Make sure your training script saves the model to this path
    path = Path("artifacts/pipeline.pkl")
    if not path.exists():
        st.error("Model file not found. Please run your training script first to create `pipeline.pkl`.")
        st.stop()
    return joblib.load(path)

# Load the trained pipeline
pipeline = load_model()

st.title("Customer Churn Prediction (Telco)")
st.markdown("Enter customer details on the left. The model will estimate the **probability of churn** and classify it.")

# Define all possible categories for one-hot encoding, matching the training data.
all_categorical_columns = {
    'gender': ['Female', 'Male'],
    'Partner': ['No', 'Yes'],
    'Dependents': ['No', 'Yes'],
    'PhoneService': ['No', 'Yes'],
    'MultipleLines': ['No', 'No phone service', 'Yes'],
    'InternetService': ['DSL', 'Fiber optic', 'No'],
    'OnlineSecurity': ['No', 'No internet service', 'Yes'],
    'OnlineBackup': ['No', 'No internet service', 'Yes'],
    'DeviceProtection': ['No', 'No internet service', 'Yes'],
    'TechSupport': ['No', 'No internet service', 'Yes'],
    'StreamingTV': ['No', 'No internet service', 'Yes'],
    'StreamingMovies': ['No', 'No internet service', 'Yes'],
    'Contract': ['Month-to-month', 'One year', 'Two year'],
    'PaperlessBilling': ['No', 'Yes'],
    'PaymentMethod': ['Bank transfer (automatic)', 'Credit card (automatic)', 'Electronic check', 'Mailed check'],
    'Churn': ['No', 'Yes']
}

with st.sidebar:
    st.header("Customer Inputs")
    
    # Corrected sidebar inputs with proper dependencies
    gender = st.selectbox("Gender", all_categorical_columns['gender'])
    SeniorCitizen = st.selectbox("SeniorCitizen (0/1)", [0, 1])
    Partner = st.selectbox("Partner", all_categorical_columns['Partner'])
    Dependents = st.selectbox("Dependents", all_categorical_columns['Dependents'])
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=12, step=1)
    PhoneService = st.selectbox("PhoneService", all_categorical_columns['PhoneService'])

    if PhoneService == "Yes":
        MultipleLines = st.selectbox("MultipleLines", ['No', 'Yes'])
    else:
        MultipleLines = "No phone service"
        st.caption("MultipleLines: No phone service")
    
    InternetService = st.selectbox("InternetService", all_categorical_columns['InternetService'])

    # Conditional logic for internet-related services
    if InternetService != "No":
        OnlineSecurity = st.selectbox("OnlineSecurity", ['No', 'Yes'])
        OnlineBackup = st.selectbox("OnlineBackup", ['No', 'Yes'])
        DeviceProtection = st.selectbox("DeviceProtection", ['No', 'Yes'])
        TechSupport = st.selectbox("TechSupport", ['No', 'Yes'])
        StreamingTV = st.selectbox("StreamingTV", ['No', 'Yes'])
        StreamingMovies = st.selectbox("StreamingMovies", ['No', 'Yes'])
    else:
        OnlineSecurity = "No internet service"
        OnlineBackup = "No internet service"
        DeviceProtection = "No internet service"
        TechSupport = "No internet service"
        StreamingTV = "No internet service"
        StreamingMovies = "No internet service"
        st.caption("Online services: No internet service")

    Contract = st.selectbox("Contract", all_categorical_columns['Contract'])
    PaperlessBilling = st.selectbox("PaperlessBilling", all_categorical_columns['PaperlessBilling'])
    PaymentMethod = st.selectbox("PaymentMethod", all_categorical_columns['PaymentMethod'])
    MonthlyCharges = st.number_input("MonthlyCharges ($)", min_value=0.0, max_value=10000.0, value=70.0, step=1.0)
    
    calc_total = st.checkbox("Auto-calculate TotalCharges = tenure × MonthlyCharges", value=True)
    if calc_total:
        TotalCharges = float(tenure) * float(MonthlyCharges)
        st.caption(f"Computed TotalCharges = {TotalCharges:.2f}")
    else:
        TotalCharges = st.number_input("TotalCharges ($)", min_value=0.0, value=float(tenure)*float(MonthlyCharges), step=1.0)
    
    input_row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": SeniorCitizen, "Partner": Partner, 
        "Dependents": Dependents, "tenure": tenure, "PhoneService": PhoneService, 
        "MultipleLines": MultipleLines, "InternetService": InternetService, 
        "OnlineSecurity": OnlineSecurity, "OnlineBackup": OnlineBackup, 
        "DeviceProtection": DeviceProtection, "TechSupport": TechSupport, 
        "StreamingTV": StreamingTV, "StreamingMovies": StreamingMovies, 
        "Contract": Contract, "PaperlessBilling": PaperlessBilling, 
        "PaymentMethod": PaymentMethod, "MonthlyCharges": MonthlyCharges, 
        "TotalCharges": TotalCharges
    }])
    
    st.subheader("Review Inputs")
    st.dataframe(input_row, use_container_width=True)

if st.button("Predict Churn"):
    # The pipeline handles all preprocessing (one-hot encoding and scaling)
    prob = pipeline.predict_proba(input_row)[:, 1][0]
    pred = "Churn: Yes" if prob >= 0.5 else "Churn: No"

    # Nice KPI boxes
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Churn Probability", f"{prob*100:.1f}%")
    with c2:
        st.metric("Prediction", pred)

    # Simple guidance
    st.markdown("### Suggested Actions")
    if prob >= 0.7:
        st.write("- **High risk**: Offer retention discount, review support history, consider loyalty benefits.")
    elif prob >= 0.4:
        st.write("- **Medium risk**: Proactive outreach, clarify billing, upsell to longer contract if valuable.")
    else:
        st.write("- **Low risk**: Maintain experience, monitor usage patterns.")
    
    st.markdown("---")
    st.caption("Model: Logistic Regression with balanced class weights, One-Hot Encoding for categoricals, StandardScaler for numerics.")
