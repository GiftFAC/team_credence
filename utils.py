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