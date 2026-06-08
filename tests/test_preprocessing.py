import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.preprocessing import clean, split_features_target


@pytest.fixture
def raw_df():
    return pd.DataFrame({
        "customerID": ["001", "002", "003"],
        "gender": ["Male", "Female", "Male"],
        "SeniorCitizen": [0, 1, 0],
        "Partner": ["Yes", "No", "Yes"],
        "Dependents": ["No", "No", "Yes"],
        "tenure": [1, 24, 60],
        "PhoneService": ["Yes", "Yes", "No"],
        "MultipleLines": ["No", "Yes", "No phone service"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["No", "Yes", "No internet service"],
        "OnlineBackup": ["Yes", "No", "No internet service"],
        "DeviceProtection": ["No", "Yes", "No internet service"],
        "TechSupport": ["No", "No", "No internet service"],
        "StreamingTV": ["No", "Yes", "No internet service"],
        "StreamingMovies": ["No", "Yes", "No internet service"],
        "Contract": ["Month-to-month", "One year", "Two year"],
        "PaperlessBilling": ["Yes", "No", "Yes"],
        "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)"],
        "MonthlyCharges": [29.85, 56.95, 20.00],
        "TotalCharges": ["29.85", " ", "1200.00"],
        "Churn": ["No", "Yes", "No"],
    })


def test_clean_removes_customer_id(raw_df):
    df = clean(raw_df)
    assert "customerID" not in df.columns


def test_clean_total_charges_numeric(raw_df):
    df = clean(raw_df)
    assert df["TotalCharges"].dtype in ["float64", "float32"]


def test_clean_target_binary(raw_df):
    df = clean(raw_df)
    assert set(df["Churn"].unique()).issubset({0, 1})


def test_clean_no_nulls(raw_df):
    df = clean(raw_df)
    assert df.isnull().sum().sum() == 0


def test_split_features_target_shape(raw_df):
    df = clean(raw_df)
    X, y = split_features_target(df)
    assert "Churn" not in X.columns
    assert len(y) == len(X)
