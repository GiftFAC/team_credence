import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px

from utils import (
    categorize_risk,
    recommend_action,
    dashboard_metrics
)

# Configure page styling and headers
st.set_page_config(
    page_title="Credit Card Default Risk Analyzer",
    page_icon="💳",
    layout="wide"
)

# Securely load the saved Model and Scaler artifacts
@st.cache_resource
def load_artifacts():
    model_path = "best_default_dectector_model.pkl"
    scaler_path = "default_dectector_model.pkl"

    if os.path.exists(model_path) and os.path.exists(scaler_path):
        try:
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            return model, scaler
        except Exception as e:
            st.sidebar.error(f"Error loading models: {e}")
            return None, None
    return None, None

model, scaler = load_artifacts()

# Dynamic side panel navigation
st.sidebar.title("💳 Underwriting Portal")
page = st.sidebar.radio(
    "Select Dashboard View",
    ["🏠 Enterprise Overview", "🚀 Underwriter Risk Predictor", "ℹ️ About Project"]
)

if page == "🏠 Enterprise Overview":
    st.title("💳 Credit Card Default Risk Decision Center")
    st.write(
        """
        This platform leverages high-capacity machine learning pipelines to detect and mitigate
        upcoming credit card delinquency events before the billing period cycles.
        """
    )

    if model is None or scaler is None:
        st.warning("⚠️ **Model files are missing!** Please make sure 'best_default_dectector_model.pkl' and 'default_dectector_model.pkl' are placed in the root directory of your GitHub repository.")

    if "results" not in st.session_state:
        total, high, medium, low = 0, 0, 0, 0
    else:
        total, high, medium, low = dashboard_metrics(st.session_state["results"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Processed Portfolios", total)
    c2.metric("🔴 High Risk Accounts", high)
    c3.metric("🟡 Medium Risk Accounts", medium)
    c4.metric("🟢 Low Risk Accounts", low)

    st.info("💡 Navigate to the 'Underwriter Risk Predictor' page on the left sidebar to run predictions.")

elif page == "🚀 Underwriter Risk Predictor":
    st.title("🚀 Underwriter Decision Engine & Predictor")

    if model is None or scaler is None:
        st.error("⚠️ Trained model artifacts (best_default_dectector_model.pkl) or scalers (default_dectector_model.pkl) were not found in the GitHub repo.")
    else:
        st.subheader("Approach 1: Predict Single Customer Account")
        with st.form("single_input_form"):
            c1, c2, c3 = st.columns(3)
            limit_balance = c1.number_input("Limit Balance (NT$)", min_value=5000, max_value=1000000, value=50000)
            gender = c2.selectbox("Gender", ["Male", "Female"])
            education = c3.selectbox("Education", ["Graduate School", "University", "High School", "Others"])

            c4, c5, c6 = st.columns(3)
            marital_status = c4.selectbox("Marital Status", ["Married", "Single", "Others"])
            age = c5.number_input("Age", min_value=18, max_value=100, value=30)
            repayment_sep = c6.selectbox("September Repayment Status", ["Paid duly", "Use of revolving credit", "Payment delay 1 month", "Payment delay 2 months", "Others"])

            # Submit & Calculate probabilities
            submitted = st.form_submit_button("Run Decision Assessment")
            if submitted:
                # Map human values back to exact integer mappings used during model training
                gender_val = 1 if gender == "Male" else 2
                edu_map = {"Graduate School": 1, "University": 2, "High School": 3, "Others": 4}
                marriage_map = {"Married": 1, "Single": 2, "Others": 3}
                repay_map = {"Paid duly": -1, "Use of revolving credit": 0, "Payment delay 1 month": 1, "Payment delay 2 months": 2, "Others": -2}

                # Default zero vectors for historical variables
                feat_array = np.zeros(23)
                feat_array[0] = limit_balance
                feat_array[1] = gender_val
                feat_array[2] = edu_map[education]
                feat_array[3] = marriage_map[marital_status]
                feat_array[4] = age
                feat_array[5] = repay_map[repayment_sep]

                # Scale data
                scaled_feat = scaler.transform(feat_array.reshape(1, -1))
                prob = model.predict_proba(scaled_feat)[0, 1]

                risk = categorize_risk(prob)
                rec = recommend_action(risk)

                st.subheader("Individual Assessment Summary:")
                st.markdown(f"**Model Calculated Default Probability:** `{prob * 100:.2f}%`\n")
                st.markdown(f"**Assessed Portfolio Category:** `{risk}`\n")
                st.markdown(f"**Mandatory Prescriptive Action:** `{rec}`\n")

elif page == "ℹ️ About Project":
    st.header("Project Background: Credit Card Default Risk Prediction")
    st.write(
        """
        Developed for the Risk Underwriting & Collections department to proactively flag and target delinquency indicators.
        """
    )