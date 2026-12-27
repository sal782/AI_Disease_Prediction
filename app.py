from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AI Disease Prediction", layout="wide")

st.title("AI Disease Prediction — Breast Cancer Wisconsin")
st.caption("Educational/research demo powered by scikit-learn + joblib. Not for clinical diagnosis.")

MODEL_PATH = Path(__file__).resolve().parent / "models" / "disease_model.joblib"

@st.cache_resource
def load_model(path: Path):
    if not path.exists():
        return None
    return joblib.load(path)

model = load_model(MODEL_PATH)

if model is None:
    st.error(f"Model file not found at: {MODEL_PATH}")
    st.stop()

feature_names = list(getattr(model, "feature_names_in_", []))
if not feature_names:
    st.warning("Model has no feature_names_in_; using 30 generic feature inputs.")
    feature_names = [f"feature_{i}" for i in range(30)]

st.subheader("Patient Feature Inputs")
cols = st.columns(3)
values = {}

for idx, name in enumerate(feature_names):
    with cols[idx % 3]:
        values[name] = st.number_input(name, value=0.0, format="%.4f")

if st.button("Predict", type="primary"):
    X = pd.DataFrame([[values[f] for f in feature_names]], columns=feature_names)
    pred = model.predict(X)[0]

    st.success(f"Prediction: {pred}")
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        st.write("Class probabilities:", {str(c): float(p) for c, p in zip(model.classes_, probs)})
