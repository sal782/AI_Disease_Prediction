from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer

st.set_page_config(
    page_title="AI Disease Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1200px; }
        .hero-card {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f766e 100%);
            color: #f8fafc;
            padding: 1.4rem 1.6rem;
            border-radius: 14px;
            margin-bottom: 1.1rem;
            border: 1px solid rgba(255,255,255,0.08);
        }
        .hero-card h1 { margin: 0 0 0.35rem 0; font-size: 1.75rem; color: #ffffff; }
        .hero-card p { margin: 0; color: #cbd5e1; font-size: 0.95rem; }
        .result-benign {
            background: #ecfdf5; border: 1px solid #10b981; color: #065f46;
            padding: 1rem 1.2rem; border-radius: 12px; font-size: 1.05rem;
        }
        .result-malignant {
            background: #fef2f2; border: 1px solid #ef4444; color: #991b1b;
            padding: 1rem 1.2rem; border-radius: 12px; font-size: 1.05rem;
        }
        div[data-testid="stMetric"] {
            background: #f8fafc; border: 1px solid #e2e8f0;
            padding: 0.75rem 1rem; border-radius: 12px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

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
    return malignant, benign, list(data.feature_names)

st.markdown(
    """
    <div class="hero-card">
        <h1>AI Disease Prediction — Breast Cancer Wisconsin</h1>
        <p>Interactive scikit-learn + joblib inference studio • Educational & research demo only (not for clinical diagnosis)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

model = load_model(MODEL_PATH)
if model is None:
    st.error(f"Model file not found at: {MODEL_PATH}")
    st.stop()

sample_mal, sample_ben, dataset_features = get_samples()
feature_names = list(getattr(model, "feature_names_in_", [])) or dataset_features

if "inputs" not in st.session_state:
    st.session_state.inputs = {f: float(sample_ben.get(f, 0.0)) for f in feature_names}

with st.sidebar:
    st.header("Demo Controls")
    st.caption("Quickly load realistic biopsy profiles or reset inputs.")

    if st.button("Load Sample Benign", use_container_width=True):
        st.session_state.inputs = {f: float(sample_ben.get(f, 0.0)) for f in feature_names}
        st.rerun()
    if st.button("Load Sample Malignant", use_container_width=True):
        st.session_state.inputs = {f: float(sample_mal.get(f, 0.0)) for f in feature_names}
        st.rerun()
    if st.button("Reset to Zeros", use_container_width=True):
        st.session_state.inputs = {f: 0.0 for f in feature_names}
        st.rerun()

    st.divider()
    search_q = st.text_input("Filter features", placeholder="e.g. radius, concave, area")
    group_filter = st.selectbox("Feature group", ["All", "mean", "error", "worst"])
    st.divider()
    st.caption(f"Model path: `{MODEL_PATH.name}`")
    st.caption(f"Features: `{len(feature_names)}`")

m1, m2, m3 = st.columns(3)
m1.metric("Input Features", len(feature_names))
m2.metric("Model Type", type(model).__name__)
m3.metric("Classes", "Malignant (0) / Benign (1)")

tab_pred, tab_table = st.tabs(["Prediction Studio", "Input Summary & Export"])

with tab_pred:
    filtered = [
        f for f in feature_names
        if (not search_q or search_q.lower() in f.lower())
        and (
            group_filter == "All"
            or (group_filter == "error" and "error" in f.lower())
            or (group_filter != "error" and f.lower().startswith(group_filter))
        )
    ]

    cols = st.columns(3)
    values = {}
    for f in feature_names:
        values[f] = float(st.session_state.inputs.get(f, 0.0))

    for idx, name in enumerate(filtered):
        with cols[idx % 3]:
            values[name] = st.number_input(
                name,
                value=float(st.session_state.inputs.get(name, 0.0)),
                format="%.4f",
                key=f"feat_{name}",
            )
            st.session_state.inputs[name] = values[name]

    st.markdown("")
    run_col, _ = st.columns([1, 3])
    if run_col.button("Run Prediction", type="primary", use_container_width=True):
        X = pd.DataFrame([[values[f] for f in feature_names]], columns=feature_names)
        pred = int(model.predict(X)[0])
        label = LABEL_MAP.get(pred, str(pred))

        if pred == 1:
            st.markdown(
                f'<div class="result-benign"><strong>Prediction: {label}</strong> (Class {pred})</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="result-malignant"><strong>Prediction: {label}</strong> (Class {pred})</div>',
                unsafe_allow_html=True,
            )

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0]
            st.subheader("Class Probabilities")
            p_cols = st.columns(len(probs))
            for i, (c, p) in enumerate(zip(model.classes_, probs)):
                cname = LABEL_MAP.get(int(c), str(c))
                with p_cols[i]:
                    st.metric(f"{cname} ({c})", f"{p:.2%}")
                    st.progress(float(p))

with tab_table:
    df_inputs = pd.DataFrame(
        [{"feature": f, "value": st.session_state.inputs.get(f, 0.0)} for f in feature_names]
    )
    st.dataframe(df_inputs, use_container_width=True, hide_index=True)
    st.download_button(
        "Download Inputs as CSV",
        data=df_inputs.to_csv(index=False).encode("utf-8"),
        file_name="patient_inputs.csv",
        mime="text/csv",
    )