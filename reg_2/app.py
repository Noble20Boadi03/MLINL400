import joblib
import pandas as pd
import streamlit as st
from pathlib import Path


@st.cache_resource
def load_artifact(path: str = "models/student_exam_model.joblib"):
    artifact_path = Path(path)
    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {artifact_path}. Train it first (python scripts/train_model.py)."
        )
    return joblib.load(artifact_path)


st.set_page_config(page_title="Student Exam Score Predictor", page_icon="🎓", layout="centered")
st.title("🎓 Student Exam Score Predictor")
st.caption("Predict exam score using age, gender, height, weight, and study hours.")

artifact = load_artifact()
pipe = artifact["pipeline"]
feature_cols = artifact["feature_cols"]

with st.sidebar:
    st.header("About")
    st.write("This app loads a trained scikit-learn pipeline and predicts exam scores.")
    st.write("Model: Linear Regression with preprocessing (scaling + one-hot).")
    st.write("Train via: `python scripts/train_model.py`.")
    metrics = artifact.get("metrics", {})
    if metrics:
        st.metric("R² (test)", f"{metrics.get('r2_test', float('nan')):.3f}")

st.subheader("Single Prediction")
with st.form("single_pred"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=16, max_value=80, value=21, step=1)
        gender = st.selectbox("Gender", options=["male", "female"], index=0)
        hours = st.number_input("Hours of learning", min_value=0.0, max_value=15.0, value=5.0, step=0.5)
    with col2:
        height = st.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=170.0, step=0.5)
        weight = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=65.0, step=0.5)

    submitted = st.form_submit_button("Predict")

if submitted:
    row = pd.DataFrame([
        {
            "age": int(age),
            "gender": gender,
            "height": float(height),
            "weight": float(weight),
            "hours of learning": float(hours),
        }
    ], columns=feature_cols)

    pred = pipe.predict(row)[0]
    st.success(f"Predicted exam score: {pred:.1f}")

st.subheader("Batch Prediction")
st.caption("Upload a CSV with columns: age, gender, height, weight, hours of learning")
file = st.file_uploader("CSV file", type=["csv"]) 
if file is not None:
    try:
        df = pd.read_csv(file)
        missing = [c for c in feature_cols if c not in df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            preds = pipe.predict(df[feature_cols])
            out = df.copy()
            out["predicted exam score"] = preds
            st.dataframe(out.head(20))
            st.download_button(
                label="Download predictions",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
            )
    except Exception as e:
        st.exception(e)
