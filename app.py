from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "dataset.csv"
MODEL_PATH = ROOT / "models" / "disease_model.joblib"
TARGET_COL = "target"

st.set_page_config(page_title="Breast Cancer Prediction", layout="wide")
st.title("AI Disease Prediction — Breast Cancer Wisconsin")
st.caption("Educational/research demo powered by scikit-learn + joblib. Not for clinical diagnosis.")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_reference_data():
    df = pd.read_csv(DATA_PATH)
    return df.drop(columns=[TARGET_COL])

model = load_model()
X_ref = load_reference_data()

st.subheader("Patient Feature Inputs")
cols = st.columns(3)

inputs = {}
for idx, feature in enumerate(X_ref.columns):
    series = X_ref[feature]
    min_val = float(series.min())
    max_val = float(series.max())
    default_val = float(series.median())
    step = (max_val - min_val) / 200 if max_val > min_val else 0.01
    with cols[idx % 3]:
        inputs[feature] = st.number_input(
            label=feature,
            min_value=min_val,
            max_value=max_val,
            value=default_val,
            step=float(f"{step:.6g}"),
            format="%.4f",
        )

if st.button("Predict", type="primary"):
    input_df = pd.DataFrame([inputs])[X_ref.columns]
    pred = int(model.predict(input_df)[0])
    probs = model.predict_proba(input_df)[0] if hasattr(model, "predict_proba") else None

    label = "Benign (1)" if pred == 1 else "Malignant (0)"
    st.success(f"Prediction: **{label}**")

    if probs is not None:
        m_col, b_col = st.columns(2)
        m_col.metric("Malignant (0) Probability", f"{probs[0]:.2%}")
        b_col.metric("Benign (1) Probability", f"{probs[1]:.2%}")
