import streamlit as st
import pandas as pd
import joblib

from preprocessing import clean_uploaded_telco_data  
st.set_page_config(page_title="Churn Predictor", layout="wide")
st.title("📉 Telco Churn Prediction")

@st.cache_resource
def load_artifacts():
    model = joblib.load("artifacts/best_rf.joblib")
    expected_cols = joblib.load("artifacts/expected_columns.joblib")
    return model, expected_cols

model, expected_cols = load_artifacts()

uploaded = st.file_uploader("Upload raw Telco CSV", type=["csv"])

if uploaded:
    raw_df = pd.read_csv(uploaded)
    raw_df = raw_df.drop(columns=["Churn"])

    mask = raw_df["tenure"] > 0
    X_clean = clean_uploaded_telco_data(raw_df, expected_columns=expected_cols)  

    proba = model.predict_proba(X_clean)[:, 1]
    pred = (proba >= 0.5).astype(int)

    out = raw_df.copy()
    out["churn_probability"] = pd.NA
    out["churn_prediction"] = pd.NA

    out.loc[mask, "churn_probability"] = proba
    out.loc[mask, "churn_prediction"] = pred

    st.dataframe(out.head(50))
    st.download_button(
        "Download predictions CSV",
        out.to_csv(index=False).encode("utf-8"),
        "churn_predictions.csv",
        "text/csv",
    )
else:
    st.info("Upload a CSV to generate predictions.")
