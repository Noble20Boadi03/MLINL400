#!/usr/bin/env python3
"""
Streamlit app to predict height (cm) from age using the saved
linear regression model.

Run:
  streamlit run web_deploys/streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import joblib
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "deployed_models" / "age_height_linear_regression.joblib"


@st.cache_resource(show_spinner=False)
def load_model(model_path: Path):
    obj = joblib.load(model_path)
    if isinstance(obj, dict) and "model" in obj:
        return obj
    return {"model": obj, "feature_names": ["age"], "target_name": "height_cm"}


def main() -> None:
    st.set_page_config(page_title="Age → Height Predictor", page_icon="📐", layout="centered")
    st.title("📐 Age → Height Predictor")
    st.write("Predicts height (cm) from a given age using the saved linear regression model.")

    # Sidebar: choose model path
    st.sidebar.header("Model Settings")
    model_path_str = st.sidebar.text_input(
        "Model path",
        value=str(DEFAULT_MODEL_PATH),
        help="Path to the saved joblib model (default from deployed_models)",
    )
    model_path = Path(model_path_str)

    if not model_path.exists():
        st.error(f"Model file not found: {model_path}. Run `python main.py` to generate and save the model.")
        st.stop()

    try:
        bundle = load_model(model_path)
        model = bundle["model"]
        feature_names = bundle.get("feature_names", ["age"])  # informative
        target_name = bundle.get("target_name", "height_cm")
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        st.stop()

    with st.expander("Model info", expanded=False):
        st.write({
            "model_type": type(model).__name__,
            "feature_names": feature_names,
            "target_name": target_name,
            "model_path": str(model_path.resolve()),
        })

    # Input age
    st.subheader("Enter age")
    age = st.number_input("Age (years)", min_value=0, max_value=120, value=30, step=1)

    if st.button("Predict height"):
        try:
            X = np.array([[float(age)]], dtype=float)
            yhat = float(model.predict(X)[0])
            st.success(f"Predicted height: {yhat:.1f} cm")
        except Exception as e:
            st.error(f"Prediction failed: {e}")


if __name__ == "__main__":
    main()

