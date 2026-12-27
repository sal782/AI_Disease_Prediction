from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer

st.set_page_config(page_title="AI Disease Prediction", layout="wide")

st.title("AI Disease Prediction — Breast Cancer Wisconsin")
st.caption("Educational/research demo powered by scikit-learn + joblib. Not for clinical diagnosis.")

MODEL_PATH = Path(__file__).resolve().parent / "models" / "disease_model.joblib"
LABEL_MAP = {0: "Malignant", 1: "Benign"}

@st.cache_resource
def load_model(path: Path):
    if not path.exists():
        return None
    return joblib.load(path)

@st.cache_data
def get_samples():
    data = load_breast_cancer(as_frame=True)
    df = data.frame
    malignant = df[df["target"] == 0].iloc[0].drop("target").to_dict()
    benign = df[df["target"] == 1].iloc[0].drop("target").to_dict()
    return malignant, benign

model = load_model(MODEL_PATH)
if model is None:
    st.error(f"Model file not found at: {MODEL_PATH}")
    st.stop()

feature_names = list(getattr(model, "feature_names_in_", []))
if not feature_names:
    data = load_breast_cancer(as_frame=True)
    feature_names = list(data.feature_names)

sample_mal, sample_ben = get_samples()

if "inputs" not in st.session_state:
    st.session_state.inputs = {f: float(sample_ben.get(f, 0.0)) for f in feature_names}

st.subheader("Quick Demo Presets")
p1, p2, p3 = st.columns(3)
if p1.button("Load Sample Benign"):
    st.session_state.inputs = {f: float(sample_ben.get(f, 0.0)) for f in feature_names}
    st.rerun()
if p2.button("Load Sample Malignant"):
    st.session_state.inputs = {f: float(sample_mal.get(f, 0.0)) for f in feature_names}
    st.rerun()
if p3.button("Reset to Zeros"):
    st.session_state.inputs = {f: 0.0 for f in feature_names}
    st.rerun()

st.subheader("Patient Feature Inputs")
cols = st.columns(3)
values = {}
for idx, name in enumerate(feature_names):
    with cols[idx % 3]:
        values[name] = st.number_input(
            name,
            value=float(st.session_state.inputs.get(name, 0.0)),
            format="%.4f",
            key=f"feat_{name}",
        )

if st.button("Predict", type="primary"):
    X = pd.DataFrame([[values[f] for f in feature_names]], columns=feature_names)
    pred = int(model.predict(X)[0])
    label = LABEL_MAP.get(pred, str(pred))

    if pred == 1:
        st.success(f"Prediction: **{label}** (class {pred})")
    else:
        st.error(f"Prediction: **{label}** (class {pred})")

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        st.subheader("Class Probabilities")
        for c, p in zip(model.classes_, probs):
            cname = LABEL_MAP.get(int(c), str(c))
            st.write(f"**{cname} ({c})**: {p:.2%}")
            st.progress(float(p))