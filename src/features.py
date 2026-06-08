import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES


STREAMING_COLS = ["StreamingTV", "StreamingMovies"]
SECURITY_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
SERVICE_COLS = [
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        service_cols_present = [c for c in SERVICE_COLS if c in df.columns]
        df["num_services"] = df[service_cols_present].apply(
            lambda row: (row == 1).sum() + (row == "Yes").sum(), axis=1
        )

        if "TotalCharges" in df.columns and "tenure" in df.columns:
            safe_tenure = df["tenure"].replace(0, np.nan)
            df["avg_monthly_spend"] = df["TotalCharges"] / safe_tenure
            df["avg_monthly_spend"] = df["avg_monthly_spend"].fillna(df["MonthlyCharges"])
        
        if "tenure" in df.columns:
            df["is_long_term"] = (df["tenure"] >= 24).astype(int)

        security_cols_present = [c for c in SECURITY_COLS if c in df.columns]
        if security_cols_present:
            df["has_security_bundle"] = (
                df[security_cols_present].apply(
                    lambda row: ((row == 1) | (row == "Yes")).sum(), axis=1
                ) >= 2
            ).astype(int)

        return df


def build_preprocessor() -> ColumnTransformer:
    numerical_cols = NUMERICAL_FEATURES + [
        "num_services", "avg_monthly_spend", "is_long_term", "has_security_bundle"
    ]

    ordinal_cats = ["MultipleLines", "InternetService", "Contract", "PaymentMethod"]

    binary_passthrough = [
        "gender", "SeniorCitizen", "Partner", "Dependents",
        "PhoneService", "PaperlessBilling",
    ]

    service_string_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            (
                "cat_ordinal",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                ordinal_cats + service_string_cols,
            ),
            ("passthrough", "passthrough", binary_passthrough),
        ],
        remainder="drop",
    )

    return preprocessor


def build_pipeline(classifier) -> Pipeline:
    return Pipeline(
        steps=[
            ("feature_engineer", ChurnFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )
