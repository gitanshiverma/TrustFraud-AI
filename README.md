# TrustFraud AI

Explainable and uncertainty-aware financial fraud detection.

## Features
- **Fraud classification:** Logistic Regression, Random Forest and XGBoost compared
- **Anomaly detection:** Isolation Forest
- **Explainability:** SHAP values for the XGBoost score
- **Uncertainty:** isotonic calibration and class-conditional conformal prediction ("Fraud", "Legit" or "Review")
- **Drift check:** performance across three successive time blocks of test data
- **Dashboard:** Streamlit

## Dataset
[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection). Download `train_transaction.csv` after accepting the competition rules and place it in `data/`. Do not commit the data to GitHub.

## Setup
```
pip install -r requirements.txt
python train.py
streamlit run app.py
```
`train.py` creates `model.joblib`, which the dashboard needs. It uses the first 100,000 rows by default; set `NROWS = None` for the full data.

## Method
Data is split by time: 70% training, 7.5% calibration, 7.5% conformal thresholds, 15% test. The calibration block is also used to compare the three models. XGBoost is used for the later steps.

## Files
| File | Purpose |
|---|---|
| `train.py` | Preprocessing, training, evaluation |
| `app.py` | Dashboard |
| `requirements.txt` | Dependencies |

## Results
IEEE-CIS, first 100,000 transactions, time-based split.

| Model | Validation PR-AUC |
|---|---|
| Logistic Regression | 0.429 |
| Random Forest | 0.570 |
| XGBoost | **0.660** |

Test PR-AUC: XGBoost (calibrated) 0.477, Isolation Forest 0.057.

### Over time (test data, target coverage 0.90)
| Block | PR-AUC | Legit coverage | Fraud coverage | Review rate |
|---|---|---|---|---|
| 1 (oldest) | 0.640 | 0.919 | 0.949 | 0.411 |
| 2 | 0.436 | 0.912 | 0.908 | 0.424 |
| 3 (newest) | 0.380 | 0.912 | 0.878 | 0.441 |

PR-AUC and fraud coverage fall in later blocks. This is consistent with concept drift, but does not prove it: fraud rates per block have not been compared and the sample is limited.

## Limitations
- Many features are anonymised, so some explanations are hard to interpret.
- Conformal coverage is not guaranteed when the data drifts over time.
- Evaluated on a single dataset.
- 41-44% of test transactions are sent to review, which is too high for practical use.
