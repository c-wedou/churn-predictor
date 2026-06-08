import pandas as pd
import numpy as np
import requests
from io import StringIO
from pathlib import Path

from config import DATA_URL, DATA_DIR, TARGET, DROP_COLUMNS


def load_data(path: Path | None = None) -> pd.DataFrame:
    if path and path.exists():
        df = pd.read_csv(path)
    else:
        response = requests.get(DATA_URL, timeout=10)
        response.raise_for_status()
        df = pd.read_csv(StringIO(response.text))
        DATA_DIR.mkdir(exist_ok=True)
        df.to_csv(DATA_DIR / "telco_churn.csv", index=False)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"])

    df[TARGET] = (df[TARGET].str.strip().str.lower() == "yes").astype(int)

    for col in DROP_COLUMNS:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
    for col in df.select_dtypes(include="object").columns:
        if col == TARGET:
            continue
        if set(df[col].unique()).issubset({"Yes", "No", "Male", "Female"}):
            df[col] = df[col].map(binary_map)

    return df


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y
