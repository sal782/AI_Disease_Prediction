from pathlib import Path
import hashlib
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer

st.set_page_config(
    page_title="AI Disease Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

OWNER_NAME = "Salman Ullah"
REPO_URL = "https://github.com/sal782/AI_Disease_Prediction"

st.markdown(
    """
    <style>
        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @keyframes pulseSoft {
            0%, 100% { box-shadow: 0 10px 28px rgba(15, 118, 110, 0.18); }
            50% { box-shadow: 0 14px 34px rgba(15, 118, 110, 0.30); }
        }
        .main .block-container {
            padding-top: 1.35rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
            animation: fadeUp 0.45s ease-out both;
        }
        .hero-card {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f766e 100%);
            color: #f8fafc;
            padding: 1.5rem 1.7rem;
            border-radius: 16px;
            margin-bottom: 1.15rem;
            border: 1px solid rgba(255, 255, 255, 0.10);
            animation: fadeUp 0.5s ease-out both, pulseSoft 5s ease-in-out infinite;
        }
        .hero-card h1 {
            margin: 0 0 0.4rem 0;
            font-size: 1.8rem;
            color: #ffffff;
            letter-spacing: -0.01em;
        }
        .hero-card p {
            margin: 0;
            color: #cbd5e1;
            font-size: 0.96rem;
        }
        .owner-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.22);
            color: #f8fafc;
            padding: 0.18rem 0.65rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            margin-right: 0.4rem;
        }
        .result-benign, .result-malignant {
            padding: 1.05rem 1.25rem;
            border-radius: 14px;
            font-size: 1.06rem;
            animation: fadeUp 0.35s ease-out both;
            transition: transform 0.2s ease;
        }
        .result-benign {
            background: #ecfdf5;
            border: 1px solid #10b981;
            color: #065f46;
        }
        .result-malignant {
            background: #fef2f2;
            border: 1px solid #ef4444;
            color: #991b1b;
        }
        .result-benign:hover, .result-malignant:hover {
            transform: translateY(-2px);
        }
        div[data-testid="stMetric"] {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            padding: 0.8rem 1rem;
            border-radius: 14px;
            transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-3px);
            border-color: #0f766e;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
        }
        .stButton > button {
            transition: transform 0.18s ease, box-shadow 0.18s ease !important;
        }
        .stButton > button:hover {
            transform: translateY(-1.5px);
            box-shadow: 0 6px 14px rgba(15, 23, 42, 0.12);
        }
        .footer-note {
            margin-top: 2.2rem;
            padding-top: 0.95rem;
            border-top: 1px solid #e2e8f0;
            color: #64748b;
            font-size: 0.88rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = Path(__file__).resolve().parent / "models" / "disease_model.joblib"
DEFAULT_LABEL_MAP = {0: "Malignant", 1: "Benign"}

if "label_map" not in st.session_state:
    st.session_state.label_map = dict(DEFAULT_LABEL_MAP)
if "disclaimer" not in st.session_state:
    st.session_state.disclaimer = "Educational & research demo only — not for clinical diagnosis."
if "admin_authed" not in st.session_state:
    st.session_state.admin_authed = False
if "history" not in st.session_state:
    st.session_state.history = []

import hmac

def get_admin_secret_hash() -> str:
    try:
        if "ADMIN_PASS_SHA256" in st.secrets:
            return str(st.secrets["ADMIN_PASS_SHA256"]).strip().lower().strip('"').strip("'")
    except Exception:
        pass
    return ""

def verify_admin_password(plain: str) -> bool:
    expected_hash = get_admin_secret_hash()
    if not expected_hash:
        return False
    digest = hashlib.sha256((plain or "").encode("utf-8")).hexdigest().lower()
    return hmac.compare_digest(digest, expected_hash)

@st.cache_resource
def load_model(path: Path):
    if not path.exists():
        return None
    return joblib.load(path)

@st.cache_data
def get_dataset_meta():
    data = load_breast_cancer(as_frame=True)
    df = data.frame
    malignant = df[df["target"] == 0].iloc[0].drop("target").to_dict()
    benign = df[df["target"] == 1].iloc[0].drop("target").to_dict()
    bounds = {
        col: (float(df[col].min()), float(df[col].max()))
        for col in data.feature_names
    }
    return malignant, benign, list(data.feature_names), bounds

st.markdown(
    f"""
    <div class="hero-card">
        <h1>AI Disease Prediction — Breast Cancer Wisconsin</h1>
        <p><span class="owner-badge">Owner: {OWNER_NAME}</span> {st.session_state.disclaimer}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

model = load_model(MODEL_PATH)
if model is None:
    st.error(f"Model file not found at: {MODEL_PATH}")
    st.stop()

sample_mal, sample_ben, dataset_features, feature_bounds = get_dataset_meta()
feature_names = list(getattr(model, "feature_names_in_", [])) or dataset_features

if "inputs" not in st.session_state:
    st.session_state.inputs = {f: float(sample_ben.get(f, 0.0)) for f in feature_names}

with st.sidebar:
    st.header("Demo Controls")
    st.caption(f"Owner: **{OWNER_NAME}**")
    st.markdown(f"[GitHub Repository]({REPO_URL})")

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
    st.caption(f"Model: `{MODEL_PATH.name}` | Features: `{len(feature_names)}`")
    st.caption(f"Admin status: `{'Authenticated' if st.session_state.admin_authed else 'Guest'}`")

m1, m2, m3 = st.columns(3)
m1.metric("Input Features", len(feature_names))
m2.metric("Model Type", type(model).__name__)
m3.metric("Project Owner", OWNER_NAME)

tab_pred, tab_table, tab_admin = st.tabs(["Prediction Studio", "Input Summary & Export", "Admin Dashboard"])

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
    values = {f: float(st.session_state.inputs.get(f, 0.0)) for f in feature_names}

    for idx, name in enumerate(filtered):
        with cols[idx % 3]:
            values[name] = st.number_input(
                name,
                value=float(st.session_state.inputs.get(name, 0.0)),
                format="%.4f",
                key=f"feat_{name}",
            )
            st.session_state.inputs[name] = values[name]

    out_of_range = []
    for f in feature_names:
        v = values[f]
        if not np.isfinite(v):
            out_of_range.append((f, "non-finite"))
        elif f in feature_bounds:
            lo, hi = feature_bounds[f]
            if v < lo * 0.5 or v > hi * 1.5:
                out_of_range.append((f, f"{v:.4f} outside [{lo:.2f}, {hi:.2f}]"))

    if out_of_range:
        st.warning(f"{len(out_of_range)} feature(s) look far outside training range (e.g. {out_of_range[0][0]}: {out_of_range[0][1]}).")

    st.markdown("")
    run_col, _ = st.columns([1, 3])
    if run_col.button("Run Prediction", type="primary", use_container_width=True):
        if any(not np.isfinite(values[f]) for f in feature_names):
            st.error("Cannot run prediction: one or more inputs are NaN or infinite.")
        else:
            X = pd.DataFrame([[values[f] for f in feature_names]], columns=feature_names)
            pred = int(model.predict(X)[0])
            label_map = st.session_state.label_map
            label = label_map.get(pred, str(pred))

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

            conf = None
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X)[0]
                conf = float(np.max(probs))
                st.subheader("Class Probabilities")
                p_cols = st.columns(len(probs))
                for i, (c, p) in enumerate(zip(model.classes_, probs)):
                    cname = label_map.get(int(c), str(c))
                    with p_cols[i]:
                        st.metric(f"{cname} ({c})", f"{p:.2%}")
                        st.progress(float(p))

            st.session_state.history.insert(
                0,
                {
                    "prediction": label,
                    "class": pred,
                    "confidence": f"{conf:.2%}" if conf is not None else "N/A",
                    "warnings": len(out_of_range),
                },
            )
            st.session_state.history = st.session_state.history[:10]

    if st.session_state.history:
        st.subheader("Recent Session Predictions")
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)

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

with tab_admin:
    st.subheader("Admin Verification & Controls")
    st.info("Cloud runtime changes are ephemeral (reset on reboot/redeploy). Commit permanent changes to GitHub.")

    if not st.session_state.admin_authed:
        pwd = st.text_input("Admin Password", type="password")
        if st.button("Sign in as Admin", type="primary"):
            if verify_admin_password(pwd):
                st.session_state.admin_authed = True
                st.rerun()
            else:
                expected = get_admin_secret_hash()
                if not expected:
                    st.error("ADMIN_PASS_SHA256 is not visible to the app yet. Save Secrets (single line) and reboot.")
                else:
                    st.error(f"Invalid password (loaded secret length: {len(expected)}).")
    else:
        c_top1, c_top2 = st.columns([3, 1])
        c_top1.success(f"Signed in as Admin ({OWNER_NAME})")
        if c_top2.button("Sign out", use_container_width=True):
            st.session_state.admin_authed = False
            st.rerun()

        st.markdown("#### Runtime Display Settings")
        new_disclaimer = st.text_input("Header disclaimer", value=st.session_state.disclaimer)
        c0, c1 = st.columns(2)
        lbl0 = c0.text_input("Class 0 label", value=st.session_state.label_map.get(0, "Malignant"))
        lbl1 = c1.text_input("Class 1 label", value=st.session_state.label_map.get(1, "Benign"))

        if st.button("Apply Runtime Settings"):
            st.session_state.disclaimer = new_disclaimer.strip() or st.session_state.disclaimer
            st.session_state.label_map = {0: lbl0.strip() or "0", 1: lbl1.strip() or "1"}
            st.success("Applied for this session.")

        st.markdown("#### Model & Environment Verification")
        st.write(
            {
                "owner": OWNER_NAME,
                "model_exists": MODEL_PATH.exists(),
                "model_size_bytes": MODEL_PATH.stat().st_size if MODEL_PATH.exists() else 0,
                "classes": getattr(model, "classes_", []).tolist() if hasattr(model, "classes_") else [],
                "feature_count": len(feature_names),
            }
        )
        if st.button("Clear Session History"):
            st.session_state.history = []
            st.rerun()

st.markdown(
    f'<div class="footer-note">Project Owner: <strong>{OWNER_NAME}</strong> • Repository: <a href="{REPO_URL}" target="_blank">sal782/AI_Disease_Prediction</a></div>',
    unsafe_allow_html=True,
)