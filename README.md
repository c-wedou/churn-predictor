# Churn Predictor

End-to-end machine learning pipeline for telecom customer churn prediction. Built on the IBM Telco dataset, the project covers data ingestion, feature engineering, model training with cross-validation, SHAP-based explainability, and a production-ready REST API.

## Architecture

```
churn-predictor/
├── src/
│   ├── preprocessing.py     # Data loading, cleaning, type casting
│   ├── features.py          # Feature engineering transformer + sklearn pipeline
│   ├── model.py             # Training, cross-validation, evaluation, persistence
│   └── explainability.py    # SHAP values, summary plots, single-prediction explanations
├── api/
│   └── main.py              # FastAPI endpoints: /predict, /predict/batch, /health
├── tests/
│   ├── test_preprocessing.py
│   └── test_model.py
├── config.py                # Centralized constants and hyperparameters
└── train.py                 # Training entry point
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

**Train the model:**
```bash
python train.py
```

This downloads the Telco dataset, runs a stratified train/test split, performs 5-fold cross-validation, saves the pipeline to `models/churn_pipeline.joblib`, and exports a SHAP summary plot.

**Start the API:**
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

API documentation available at `http://localhost:8000/docs`.

**Run tests:**
```bash
pytest tests/ -v
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Model load status |
| POST | `/predict` | Single customer prediction |
| POST | `/predict/batch` | Batch predictions (max 500) |

## Technical Decisions

**XGBoost over Logistic Regression**: The dataset contains non-linear interactions between contract type, tenure, and monthly charges that tree-based methods handle naturally. XGBoost also allows `scale_pos_weight` to address the class imbalance (~26% churn rate) without resampling.

**Custom `ChurnFeatureEngineer`**: Built as a scikit-learn `TransformerMixin` so it integrates into the pipeline and gets serialized with `joblib.dump`. This guarantees the same transformations are applied at training and inference without manual state management.

**SHAP TreeExplainer**: Chosen over permutation importance because it provides exact Shapley values in polynomial time for tree models, giving both global feature importance and per-prediction explanations — critical for explaining churn decisions to business stakeholders.

**`StratifiedKFold` for CV**: The dataset is imbalanced. Stratified folds preserve the churn ratio in each split, giving more reliable ROC-AUC estimates than standard KFold.

**FastAPI lifespan for model loading**: The pipeline is loaded once at startup via the `lifespan` context manager rather than on each request, avoiding repeated disk I/O under load.

## Results

After training on the full dataset:

- **ROC-AUC**: ~0.84
- **CV ROC-AUC (5-fold)**: ~0.83 +/- 0.01
- **Average Precision**: ~0.65

Top churn drivers identified by SHAP: contract type, tenure, monthly charges, internet service type, and tech support subscription.

## Dataset

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) — 7,043 customers, 20 features, 26.5% churn rate.
