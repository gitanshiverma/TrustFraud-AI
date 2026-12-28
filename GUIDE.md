# TrustFraud AI: kya karna hai

## Chalane ke steps
1. Python install karo, phir is folder mein terminal kholo.
2. `pip install -r requirements.txt`
3. Kaggle par "IEEE-CIS Fraud Detection" competition ke rules accept karke `train_transaction.csv` download karo aur `data/` folder mein rakho.
4. `python train.py`
5. `streamlit run app.py`

## Seekhne ka order (roz 2-3 ghante)
| Week | Samjho | Karo |
|---|---|---|
| 1 | pandas, class imbalance, PR-AUC | Data explore karo, train.py chalao |
| 2 | Logistic Regression, Random Forest, XGBoost | Settings badal kar validation score compare karo |
| 3 | Isolation Forest, SHAP, calibration | Dashboard par 10 transactions samjho |
| 4 | Conformal prediction, concept drift | Full data par chalao, results likho |

## Research question
Kya time ke saath fraud pattern badalne par bhi uncertainty estimate bharosemand rehta hai?
Drift table dekho: target coverage 0.90 hai. Naye blocks mein coverage girna ya review_rate badhna important finding hai. Na gire to woh bhi result hai.

## Report ke sections
Problem, Dataset, Method, Results, Limitations (anonymised features, sirf ek dataset), Future work.

## Viva ke sawaal
- Accuracy kyun nahi? Fraud bahut kam hota hai, sabko "legit" bolkar bhi accuracy high aayegi.
- Random split kyun nahi? Future ka data training mein aa jaata.
- "Review" ka matlab? Model dono mein se ek answer par pakka nahi hai.
