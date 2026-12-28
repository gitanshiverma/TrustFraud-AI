import joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as pr_auc
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

NROWS = 100_000      # full data ke liye None
ALPHA = 0.10         # conformal: target 90% coverage

# 1. Data, time ke order mein
df = pd.read_csv("data/train_transaction.csv", nrows=NROWS)
df = df.sort_values("TransactionDT").reset_index(drop=True)
n = len(df)
cut = [int(n * f) for f in (0.70, 0.775, 0.85)]
train, cal, conf, test = (df.iloc[i:j].copy() for i, j in zip([0] + cut, cut + [n]))

# 2. Preprocessing: saare rules sirf train se seekhe jaate hain
feats = [c for c in df.columns
         if c not in ("TransactionID", "TransactionDT", "isFraud")
         and train[c].isna().mean() < 0.9]
cats = {c: {v: i for i, v in enumerate(train[c].dropna().unique())}
        for c in feats if not pd.api.types.is_numeric_dtype(train[c])}
def encode(d):
    X = d[feats].copy()
    for c, m in cats.items():
        X[c] = X[c].map(m)
    return X.astype("float32")
med = encode(train).median().fillna(0)
prep = lambda d: encode(d).fillna(med)
Xtr, Xcal, Xconf, Xte = map(prep, (train, cal, conf, test))
ytr = train.isFraud

# 3. Teen models compare karo
ratio = (ytr == 0).sum() / ytr.sum()
models = {
    "LogReg": make_pipeline(StandardScaler(), LogisticRegression(
        class_weight="balanced", C=0.1, max_iter=300)),
    "RandomForest": RandomForestClassifier(n_estimators=150, min_samples_leaf=5,
        class_weight="balanced", n_jobs=-1, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=ratio,
        eval_metric="aucpr", random_state=42),
}
for name, m in models.items():
    m.fit(Xtr, ytr)
    print(f"{name:13s} validation PR-AUC: {pr_auc(cal.isFraud, m.predict_proba(Xcal)[:,1]):.3f}")
xgb = models["XGBoost"]   # main model (SHAP isi ko explain karta hai)

# 4. Calibration
iso = IsotonicRegression(out_of_bounds="clip").fit(xgb.predict_proba(Xcal)[:,1], cal.isFraud)
prob = lambda X: iso.predict(xgb.predict_proba(X)[:,1])

# 5. Conformal prediction (har class ka alag threshold)
def quantile(s):
    k = int(np.ceil((len(s) + 1) * (1 - ALPHA)))
    return np.sort(s)[min(k, len(s)) - 1]
p = prob(Xconf); y = conf.isFraud.values
q0, q1 = quantile(p[y == 0]), quantile(1 - p[y == 1])
def decide(p):
    legit, fraud = p <= q0, (1 - p) <= q1
    return np.where(fraud & ~legit, "Fraud",
           np.where(legit & ~fraud, "Legit", "Review"))

# 6. Anomaly detection
forest = IsolationForest(n_estimators=200, random_state=42).fit(Xtr)
ref = np.sort(-forest.score_samples(Xtr))

# 7. Test + drift: naye data ko 3 time blocks mein dekho
pt = prob(Xte); yt = test.isFraud.values; d = decide(pt)
unusual = -forest.score_samples(Xte)
print(f"\nTest PR-AUC: {pr_auc(yt, pt):.3f} | Isolation Forest PR-AUC: {pr_auc(yt, unusual):.3f}")
rows = []
for i, idx in enumerate(np.array_split(np.arange(len(yt)), 3), 1):
    yy, dd = yt[idx], d[idx]
    covered = np.where(yy == 1, (1 - pt[idx]) <= q1, pt[idx] <= q0)
    rows.append({"block": i, "PR_AUC": pr_auc(yy, pt[idx]),
                 "legit_coverage": covered[yy == 0].mean(),
                 "fraud_coverage": covered[yy == 1].mean() if yy.sum() else np.nan,
                 "review_rate": (dd == "Review").mean()})
drift = pd.DataFrame(rows).round(3)
print(drift.to_string(index=False))

# 8. Dashboard ke liye save
sample = Xte.head(500)
joblib.dump({"model": xgb, "X": sample, "prob": pt[:500], "decision": d[:500],
             "anomaly": np.searchsorted(ref, unusual[:500]) / len(ref),
             "drift": drift}, "model.joblib")
print("\nSaved model.joblib")
