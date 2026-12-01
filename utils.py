import pandas as pd
import numpy as np

def categorize_risk(probability):
    """Categorizes credit risk based on modeled default probability."""
    if probability < 0.25:
        return "🟢 Low Risk"
    elif probability < 0.55:
        return "🟡 Medium Risk"
    else:
        return "🔴 High Risk"

def recommend_action(risk_category):
    """Returns actionable underwriting policies depending on default risk level."""
    if risk_category == "🟢 Low Risk":
        return "Standard account management; eligible for credit limit extension features."
    elif risk_category == "🟡 Medium Risk":
        return "Flag for dynamic credit ceiling control; restrict manual card limit increases."
    else:
        return "Immediate Collections Alert. Temporarily suspend credit utilization; initiate proactive user outreach."

def dashboard_metrics(df):
    """Computes summary statistics for a processed batch of accounts."""
    total = len(df)
    high = (df['Risk Category'] == '🔴 High Risk').sum() if 'Risk Category' in df.columns else 0
    medium = (df['Risk Category'] == '🟡 Medium Risk').sum() if 'Risk Category' in df.columns else 0
    low = (df['Risk Category'] == '🟢 Low Risk').sum() if 'Risk Category' in df.columns else 0
    return total, high, medium, low

def process_batch(df, model, scaler):
    """Processes an entire dataframe batch through the scaler and model pipeline."""
    # Expected list of features used during model training
    expected_cols = [
        'limit_balance', 'gender', 'education', 'marital_status', 'age',
        'repayment_status_sep', 'repayment_status_aug', 'repayment_status_jul',
        'repayment_status_jun', 'repayment_status_may', 'repayment_status_apr',
        'bill_amt_sep', 'bill_amt_aug', 'bill_amt_jul', 'bill_amt_jun',
        'bill_amt_may', 'bill_amt_apr', 'pay_amt_sep', 'pay_amt_aug',
        'pay_amt_jul', 'pay_amt_jun', 'pay_amt_may', 'pay_amt_apr'
    ]

    # Ensure we only pass expected columns
    work_df = df[expected_cols].copy()

    # Scale features
    scaled_features = scaler.transform(work_df)

    # Run predictions
    probabilities = model.predict_proba(scaled_features)[:, 1]

    # Generate output labels
    results_df = df.copy()
    results_df['Default Probability'] = probabilities
    results_df['Risk Category'] = [categorize_risk(p) for p in probabilities]
    results_df['Recommended Action'] = [recommend_action(r) for r in results_df['Risk Category']]

    return results_df