import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.pipeline import Pipeline


def get_feature_names(pipeline: Pipeline, X: pd.DataFrame) -> list[str]:
    engineer = pipeline.named_steps["feature_engineer"]
    X_engineered = engineer.transform(X)

    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = []

    for name, transformer, cols in preprocessor.transformers_:
        if name == "remainder":
            if hasattr(preprocessor, "_remainder"):
                idx = preprocessor._remainder[2]
                remainder_cols = [X_engineered.columns[i] for i in idx]
                feature_names.extend(remainder_cols)
        else:
            feature_names.extend(cols)

    return feature_names


def compute_shap_values(pipeline: Pipeline, X: pd.DataFrame) -> tuple:
    engineer = pipeline.named_steps["feature_engineer"]
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_engineered = engineer.transform(X)
    X_processed = preprocessor.transform(X_engineered)

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(X_processed)

    return shap_values, explainer.expected_value


def plot_summary(
    pipeline: Pipeline,
    X: pd.DataFrame,
    output_path: Path | None = None,
    max_display: int = 15,
) -> None:
    engineer = pipeline.named_steps["feature_engineer"]
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_engineered = engineer.transform(X)
    X_processed = preprocessor.transform(X_engineered)

    try:
        feature_names = get_feature_names(pipeline, X)
    except Exception:
        feature_names = [f"feature_{i}" for i in range(X_processed.shape[1])]

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(X_processed)

    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(
        shap_values,
        X_processed,
        feature_names=feature_names,
        max_display=max_display,
        show=False,
    )

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def explain_single(
    pipeline: Pipeline,
    X_single: pd.DataFrame,
) -> dict:
    shap_values, base_value = compute_shap_values(pipeline, X_single)

    try:
        feature_names = get_feature_names(pipeline, X_single)
    except Exception:
        feature_names = [f"feature_{i}" for i in range(shap_values.shape[1])]

    contributions = dict(zip(feature_names, shap_values[0].tolist()))
    sorted_contributions = dict(
        sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)
    )

    return {
        "base_value": float(base_value),
        "contributions": sorted_contributions,
        "top_factors": list(sorted_contributions.keys())[:5],
    }
