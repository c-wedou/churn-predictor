import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.preprocessing import clean, split_features_target
from src.model import train, evaluate


@pytest.fixture
def sample_data():
    np.random.seed(42)
    n = 200

    df = pd.DataFrame({
        "gender": np.random.randint(0, 2, n),
        "SeniorCitizen": np.random.randint(0, 2, n),
        "Partner": np.random.randint(0, 2, n),
        "Dependents": np.random.randint(0, 2, n),
        "tenure": np.random.randint(1, 72, n),
        "PhoneService": np.random.randint(0, 2, n),
        "MultipleLines": np.random.choice(["No", "Yes", "No phone service"], n),
        "InternetService": np.random.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity": np.random.choice(["No", "Yes", "No internet service"], n),
        "OnlineBackup": np.random.choice(["No", "Yes", "No internet service"], n),
        "DeviceProtection": np.random.choice(["No", "Yes", "No internet service"], n),
        "TechSupport": np.random.choice(["No", "Yes", "No internet service"], n),
        "StreamingTV": np.random.choice(["No", "Yes", "No internet service"], n),
        "StreamingMovies": np.random.choice(["No", "Yes", "No internet service"], n),
        "Contract": np.random.choice(["Month-to-month", "One year", "Two year"], n),
        "PaperlessBilling": np.random.randint(0, 2, n),
        "PaymentMethod": np.random.choice(
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n
        ),
        "MonthlyCharges": np.random.uniform(20, 120, n),
        "TotalCharges": np.random.uniform(20, 8000, n),
        "Churn": np.random.randint(0, 2, n),
    })
    return df


def test_train_returns_pipeline_and_metrics(sample_data):
    X = sample_data.drop(columns=["Churn"])
    y = sample_data["Churn"]
    pipeline, metrics, _ = train(X, y)
    assert "roc_auc" in metrics
    assert "classification_report" in metrics


def test_roc_auc_above_chance(sample_data):
    X = sample_data.drop(columns=["Churn"])
    y = sample_data["Churn"]
    pipeline, metrics, _ = train(X, y)
    assert metrics["cv_roc_auc_mean"] > 0.45


def test_pipeline_predict_proba_shape(sample_data):
    X = sample_data.drop(columns=["Churn"])
    y = sample_data["Churn"]
    pipeline, _, (X_test, _) = train(X, y)
    probas = pipeline.predict_proba(X_test)
    assert probas.shape[1] == 2
    assert (probas >= 0).all() and (probas <= 1).all()
