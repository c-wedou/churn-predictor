import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)
from xgboost import XGBClassifier

from config import RANDOM_STATE, TEST_SIZE, CV_FOLDS, XGBOOST_PARAMS, MODEL_DIR
from src.features import build_pipeline


def train(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    classifier = XGBClassifier(**XGBOOST_PARAMS)
    pipeline = build_pipeline(classifier)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_results = cross_validate(
        pipeline, X_train, y_train,
        cv=cv,
        scoring=["roc_auc", "average_precision"],
        return_train_score=False,
        n_jobs=-1,
    )

    pipeline.fit(X_train, y_train)

    metrics = evaluate(pipeline, X_test, y_test)
    metrics["cv_roc_auc_mean"] = cv_results["test_roc_auc"].mean()
    metrics["cv_roc_auc_std"] = cv_results["test_roc_auc"].std()
    metrics["cv_avg_precision_mean"] = cv_results["test_average_precision"].mean()

    return pipeline, metrics, (X_test, y_test)


def evaluate(pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    return {
        "roc_auc": roc_auc_score(y_test, y_proba),
        "avg_precision": average_precision_score(y_test, y_proba),
        "classification_report": classification_report(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def save(pipeline, path: Path | None = None) -> Path:
    path = path or MODEL_DIR / "churn_pipeline.joblib"
    joblib.dump(pipeline, path)
    return path


def load(path: Path | None = None):
    path = path or MODEL_DIR / "churn_pipeline.joblib"
    return joblib.load(path)
