# Customer Churn Prediction

A telecom company loses customers every month and only finds out after they leave. This project predicts which customers are likely to churn before it happens, so the retention team can act early.

Built as a portfolio project: data cleaning, EDA, preprocessing with Scikit-learn Pipelines, five classification models compared under cross-validation, model selection, evaluation, and a small Streamlit interface.

## Problem

Binary classification: given a customer's contract, services, tenure and charges, predict `Churn` (Yes/No).

The dataset is imbalanced (26.5% churners), so accuracy alone is misleading. The comparison therefore uses ROC-AUC for ranking, and precision / recall / F1 to describe the trade-off the business actually cares about.

## Dataset

- **IBM Telco Customer Churn** (the public Kaggle / IBM sample), included at `data/telco_churn.csv`.
- 7,043 customers, 21 columns, 19 features after dropping `customerID` and the target.
- Target: `Churn` - 5,174 stayed (73.5%), 1,869 churned (26.5%).
- Cleaning: `TotalCharges` arrives as text with blank values for brand-new customers; 11 rows with no `TotalCharges` were dropped, leaving 7,032 rows. `SeniorCitizen` is stored as 0/1 and kept numeric.

## Results

5-fold stratified cross-validation on the training split (80%), evaluated on the held-out 20% (1,407 customers). Full table in `reports/model_comparison.csv`.

| Model | CV ROC-AUC | CV F1 | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting** | **0.847** | 0.578 | 0.796 | 0.641 | 0.529 | 0.580 | **0.839** |
| Logistic Regression | 0.846 | 0.595 | 0.804 | 0.648 | 0.572 | 0.608 | 0.836 |
| Random Forest | 0.827 | 0.559 | 0.790 | 0.636 | 0.495 | 0.556 | 0.813 |
| Decision Tree | 0.825 | 0.563 | 0.790 | 0.617 | 0.559 | 0.586 | 0.823 |
| KNN (k=15) | 0.822 | 0.584 | 0.773 | 0.574 | 0.570 | 0.572 | 0.816 |

Hyperparameter tuning with `GridSearchCV` (ROC-AUC, 5 folds) improved the Random Forest from 0.827 to 0.849 CV ROC-AUC; the selected parameters are stored in `reports/metrics.json`.

### Why Gradient Boosting

The selection rule was the highest mean CV ROC-AUC, and Gradient Boosting wins narrowly (0.8472 vs 0.8461 for Logistic Regression). The margin is inside the noise, and Logistic Regression is actually better on recall (0.572 vs 0.529) and F1 (0.608 vs 0.580).

That difference is not academic. In churn, a missed churner costs a customer, while a false alarm costs one retention offer. If the business sets a recall target, Logistic Regression is the better pick, and it is also far easier to explain to a retention team. The pipeline makes that swap a one-line change, and the app loads whichever model is saved in `models/best_model.joblib`.

## What drives churn

Permutation importance on the test set (drop in ROC-AUC when a feature is shuffled), top five:

| Feature | Mean ROC-AUC drop |
|---|---:|
| Contract | 0.083 |
| tenure | 0.045 |
| InternetService | 0.015 |
| MonthlyCharges | 0.012 |
| TotalCharges | 0.010 |

Read together with the EDA figures: month-to-month contracts churn far more than one- and two-year contracts, and churn concentrates in the first months of tenure. `reports/figures/churn_by_contract.png` and `reports/figures/tenure_by_churn.png` show both.

## Figures

| | |
|---|---|
| `reports/figures/churn_balance.png` | class balance |
| `reports/figures/churn_by_contract.png` | churn rate by contract type |
| `reports/figures/tenure_by_churn.png` | tenure distribution by churn |
| `reports/figures/charges_by_churn.png` | monthly charges by churn |
| `reports/figures/roc_curve.png` | ROC curve, test set |
| `reports/figures/pr_curve.png` | precision-recall curve, test set |
| `reports/figures/confusion_matrix.png` | confusion matrix, test set |
| `reports/figures/feature_importance.png` | top 12 permutation importances |

## Repository structure

```
customer-churn-prediction/
├── data/
│   └── telco_churn.csv          # raw IBM Telco dataset
├── notebooks/
│   └── 01_eda.ipynb             # exploratory analysis, executed with outputs
├── src/
│   ├── data.py                  # loading and cleaning
│   ├── features.py              # ColumnTransformer: scaling + one-hot
│   ├── eda.py                   # EDA figures
│   ├── train.py                 # 5 models, CV, GridSearchCV, model selection
│   └── evaluate.py              # ROC / PR / confusion matrix / importance
├── models/
│   └── best_model.joblib        # fitted pipeline (preprocessing + classifier)
├── app/
│   └── streamlit_app.py         # churn probability from customer details
├── reports/
│   ├── figures/
│   ├── metrics.json
│   ├── model_comparison.csv
│   └── feature_importance.csv
├── requirements.txt
└── README.md
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.eda                  # EDA figures
python -m src.train                # train, compare, save the best model
python -m src.evaluate             # evaluation figures and report
streamlit run app/streamlit_app.py # the interface
```

All commands run from the repository root. `train.py` writes `models/best_model.joblib` and `reports/metrics.json`, and `evaluate.py` and the app both read that artefact, so run training first.

## Limitations

- The dataset is a static 2019-era snapshot; churn drivers shift over time and a real deployment needs periodic retraining.
- No cost matrix was supplied, so the decision threshold is the default 0.5. A retention budget would set it explicitly.
- The model is not calibrated for individual decisions, only for ranking.
- The app is a demo, not a production service.

## Next steps

- Threshold tuning against a stated retention budget.
- SHAP values for per-customer explanations.
- Probability calibration (isotonic / Platt) before the scores are used as risk numbers.

---

اقرأ النسخة العربية: [README.ar.md](README.ar.md)
