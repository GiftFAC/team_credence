
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px

from utils import (
    categorize_risk,
    recommend_action,
    dashboard_metrics,
    process_batch
)

# Configure page styling and headers
st.set_page_config(
    page_title="Credit Card Default Risk Analyzer(team_credence)",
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
    ["🏠 Enterprise Overview", "🚀 Underwriter Risk Predictor", "📥 Batch Portfolio Predictor", "ℹ️ About Project"]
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

    # Pull dynamically updated stats from batch file uploads if available
    if "batch_results" not in st.session_state:
        total, high, medium, low = 0, 0, 0, 0
        st.info("💡 No batch portfolio has been loaded yet. Navigate to the '📥 Batch Portfolio Predictor' page on the left sidebar to upload client data.")
    else:
        total, high, medium, low = dashboard_metrics(st.session_state["batch_results"])
        st.success(f"📊 Dynamically displaying metrics for your uploaded portfolio ({total} active client accounts).")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Processed Portfolios", total)
    c2.metric("🔴 High Risk Accounts", high)
    c3.metric("🟡 Medium Risk Accounts", medium)
    c4.metric("🟢 Low Risk Accounts", low)

    # If batch data exists, display a visual breakdown chart
    if "batch_results" in st.session_state:
        st.subheader("📊 Portfolio Risk Category Breakdown")
        fig = px.pie(
            st.session_state["batch_results"],
            names="Risk Category",
            color="Risk Category",
            color_discrete_map={"🟢 Low Risk": "#2ca02c", "🟡 Medium Risk": "#bcbd22", "🔴 High Risk": "#d62728"},
            hole=0.4
        )
        st.plotly_chart(fig, use_container_width=True)

elif page == "🚀 Underwriter Risk Predictor":
    st.title("🚀 Underwriter Decision Engine & Predictor")

    if model is None or scaler is None:
        st.error("⚠️ Trained model artifacts (best_default_dectector_model.pkl) or scalers (default_dectector_model.pkl) were not found in the GitHub repo.")
    else:
        st.subheader("Predict Single Customer Account")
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
                try:
                    gender_val = 1 if gender == "Male" else 2
                    edu_map = {"Graduate School": 1, "University": 2, "High School": 3, "Others": 4}
                    marriage_map = {"Married": 1, "Single": 2, "Others": 3}
                    repay_map = {"Paid duly": -1, "Use of revolving credit": 0, "Payment delay 1 month": 1, "Payment delay 2 months": 2, "Others": -2}

                    # Setup full 23 feature array with realistic averages rather than raw zeros to protect prediction math
                    feat_array = np.zeros(23)
                    feat_array[0] = limit_balance
                    feat_array[1] = gender_val
                    feat_array[2] = edu_map[education]
                    feat_array[3] = marriage_map[marital_status]
                    feat_array[4] = age
                    feat_array[5] = repay_map[repayment_sep]

                    # Fill remaining repayment status columns with September value as proxy
                    for idx in range(6, 11):
                        feat_array[idx] = repay_map[repayment_sep]

                    # Fill billing amounts with robust NT$ 45,000 baseline averages
                    for idx in range(11, 17):
                        feat_array[idx] = 45000.0

                    # Fill previous payment features with robust NT$ 5,000 averages
                    for idx in range(17, 23):
                        feat_array[idx] = 5000.0

                    # Scale and predict safely
                    scaled_feat = scaler.transform(feat_array.reshape(1, -1))
                    prob = model.predict_proba(scaled_feat)[0, 1]

                    risk = categorize_risk(prob)
                    rec = recommend_action(risk)

                    st.subheader("Individual Assessment Summary:")
                    st.markdown(f"**Model Calculated Default Probability:** `{prob * 100:.2f}%`\n")
                    st.markdown(f"**Assessed Portfolio Category:** `{risk}`\n")
                    st.markdown(f"**Mandatory Prescriptive Action:** `{rec}`\n")
                except Exception as e:
                    st.error(f"Calculation error: {e}. Please verify configurations.")

elif page == "📥 Batch Portfolio Predictor":
    st.title("📥 Bulk Portfolio Prediction Engine")
    st.write("Upload a customer CSV file with billing history, and get dynamic, bulk default-risk predictions in real time.")

    if model is None or scaler is None:
        st.error("⚠️ Trained model artifacts or scalers are missing. Cannot process CSV uploads.")
    else:
        uploaded_file = st.file_uploader("Choose a CSV File containing customer profiles", type=["csv"])

        if uploaded_file is not None:
            try:
                input_df = pd.read_csv(uploaded_file)
                st.success("📂 File loaded successfully! Click below to begin underwriting batch prediction.")

                if st.button("⚡ Run Batch Risk Assessment"):
                    with st.spinner("Running models over client data..."):
                        results_df = process_batch(input_df, model, scaler)

                        # Save to session state to update the Enterprise Overview metrics
                        st.session_state["batch_results"] = results_df

                        st.subheader("📋 Batch Prediction Output (Preview)")
                        st.dataframe(
                            results_df[["limit_balance", "age", "Default Probability", "Risk Category", "Recommended Action"]].head(20)
                        )

                        # Download processed CSV button
                        output_csv = results_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download Fully Processed Predictions Spreadsheet",
                            data=output_csv,
                            file_name="default_predictions_output.csv",
                            mime="text/csv"
                        )
            except Exception as e:
                st.error(f"❌ File processing error: {e}. Please ensure columns align exactly with training configurations.")

elif page == "ℹ️ About Project":
    st.header("Project Background: Credit Card Default Risk Prediction")
    st.write(
        """
        Developed for the Risk Underwriting & Collections department to proactively flag and target delinquency indicators.
        """
    )