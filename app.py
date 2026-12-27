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