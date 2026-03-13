import joblib
import pandas as pd
import streamlit as st
from pathlib import Path


MODEL_PATH = "models/regression_1_model.joblib"  # must be saved from regression_1.ipynb
FEATURE_NAME = "hours of learning"  # single feature only


@st.cache_resource
def load_model(path: str = MODEL_PATH):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Model not found at {p}. Save your trained model from regression_1.ipynb to this path."
        )
    obj = joblib.load(p)
    # Support either a raw estimator/pipeline or our earlier artifact dict
    if isinstance(obj, dict) and "pipeline" in obj:
        return obj["pipeline"]
    return obj


st.set_page_config(page_title="Exam Score (Hours Only)", page_icon="🎓", layout="centered")
st.title("🎓 Exam Score Predictor — Hours Only")
st.caption("Uses exactly the model trained in regression_1.ipynb on the single feature: hours of learning.")

try:
    model = load_model()
except Exception as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    st.header("Model Source")
    st.write(
        f"Expected a fitted model saved at `{MODEL_PATH}` from `regression_1.ipynb`."
    )
    st.write(f"Single input feature: `{FEATURE_NAME}`")

st.subheader("Single Prediction")
with st.form("single_pred_hours"):
    hours = st.number_input("Hours of learning", min_value=0.0, max_value=24.0, value=5.0, step=0.5)
    submitted = st.form_submit_button("Predict")

if submitted:
    row = pd.DataFrame([{FEATURE_NAME: float(hours)}])
    pred = float(model.predict(row)[0])
    st.success(f"Predicted exam score: {pred:.1f}")

st.subheader("Batch Prediction")
st.caption(f"Upload a CSV with a single column: `{FEATURE_NAME}`")
file = st.file_uploader("CSV file", type=["csv"]) 
if file is not None:
    try:
        df = pd.read_csv(file)
        if FEATURE_NAME not in df.columns:
            st.error(f"Missing required column: `{FEATURE_NAME}`")
        else:
            preds = model.predict(df[[FEATURE_NAME]])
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

