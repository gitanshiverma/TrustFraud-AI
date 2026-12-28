import joblib, pandas as pd, streamlit as st, xgboost

a = joblib.load("model.joblib")
st.title("TrustFraud AI")
i = st.number_input("Test transaction number", 0, len(a["X"]) - 1, 0)
row = a["X"].iloc[[i]]

c1, c2, c3 = st.columns(3)
c1.metric("Fraud probability", f"{a['prob'][i]:.1%}")
c2.metric("Decision", str(a["decision"][i]))
c3.metric("Unusual than % of past", f"{a['anomaly'][i]:.0%}")

st.subheader("XGBoost score par kis feature ka asar? (SHAP)")
contrib = a["model"].get_booster().predict(xgboost.DMatrix(row), pred_contribs=True)[0][:-1]
s = pd.Series(contrib, index=row.columns)
top = s[s.abs().sort_values(ascending=False).head(8).index]
st.bar_chart(top)
st.caption("Positive = fraud ki taraf, negative = legit ki taraf (calibration se pehle ka score).")

st.subheader("Drift: time ke saath performance")
st.dataframe(a["drift"], hide_index=True)
