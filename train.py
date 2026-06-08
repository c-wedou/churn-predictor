import sys
import json
import logging
from pathlib import Path

from config import DATA_DIR, MODEL_DIR
from src.preprocessing import load_data, clean, split_features_target
from src.model import train, save
from src.explainability import plot_summary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    logger.info("Loading data")
    df_raw = load_data(DATA_DIR / "telco_churn.csv")

    logger.info("Cleaning data — shape: %s", df_raw.shape)
    df = clean(df_raw)

    X, y = split_features_target(df)
    logger.info("Class distribution: %s", y.value_counts().to_dict())

    logger.info("Training model")
    pipeline, metrics, (X_test, y_test) = train(X, y)

    logger.info("ROC-AUC: %.4f", metrics["roc_auc"])
    logger.info("Avg Precision: %.4f", metrics["avg_precision"])
    logger.info("CV ROC-AUC: %.4f +/- %.4f", metrics["cv_roc_auc_mean"], metrics["cv_roc_auc_std"])
    logger.info("\n%s", metrics["classification_report"])

    model_path = save(pipeline)
    logger.info("Model saved to %s", model_path)

    metrics_path = MODEL_DIR / "metrics.json"
    serializable = {k: v for k, v in metrics.items() if k != "classification_report"}
    with open(metrics_path, "w") as f:
        json.dump(serializable, f, indent=2)

    logger.info("Generating SHAP summary plot")
    plot_summary(
        pipeline,
        X_test.head(500),
        output_path=MODEL_DIR / "shap_summary.png",
    )

    logger.info("Done")


if __name__ == "__main__":
    main()
