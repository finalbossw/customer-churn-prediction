# Customer Churn Prediction

A reproducible machine-learning workflow that estimates customer churn risk from tenure, charges, support activity and service choices.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train.py
python predict.py --tenure 8 --monthly-charges 95 --support-tickets 3
```

`train.py` generates synthetic data, builds a preprocessing/model pipeline, performs a stratified holdout evaluation and saves the fitted pipeline.

## Methods
- Median imputation and standardization for numeric variables.
- Most-frequent imputation and one-hot encoding for categorical variables.
- Random Forest classifier with class weighting.
- Classification report, confusion matrix and ROC-AUC.

## Important interpretation note
The data is synthetic. Metrics demonstrate the workflow and must not be presented as evidence of real-world model performance. In a real deployment, validate on representative, time-separated data and review precision/recall trade-offs before using scores operationally.

## Suggested extensions
Add cross-validation, calibration, threshold tuning, SHAP explanations, drift monitoring and a Streamlit scoring interface.
