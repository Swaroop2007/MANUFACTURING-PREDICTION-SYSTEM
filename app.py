import json
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image

from src.features import FEATURE_GROUPS, image_features

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "best_model.joblib"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"

st.set_page_config(page_title="Bottle Defect Screening", page_icon="🧪", layout="wide")
st.title("Manufacturing Quality Prediction System")
st.caption("MVTec AD Bottle image-level defect-screening prototype")

if not MODEL_PATH.exists():
    st.warning("Train the models first by running: python -m src.train")
    st.stop()

bundle = joblib.load(MODEL_PATH)
metrics_data = (
    json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    if METRICS_PATH.exists()
    else {}
)
uploaded = st.file_uploader(
    "Choose a bottle image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
)

if uploaded is not None:
    image = Image.open(BytesIO(uploaded.getvalue())).convert("RGB")
    vector = image_features(image).reshape(1, -1)
    scaled = bundle["scaler"].transform(vector)
    anomaly_score = float(-bundle["estimator"].decision_function(scaled)[0])
    threshold = float(bundle["threshold"])
    defective = anomaly_score >= threshold

    left, right = st.columns(2)
    with left:
        st.image(image, caption="Uploaded bottle image", use_container_width=True)
    with right:
        if defective:
            st.error("Prediction: potentially defective - please review")
        else:
            st.success("Prediction: similar to the normal training examples")
        st.metric("Anomaly score", f"{anomaly_score:.4f}")
        st.metric("Decision threshold", f"{threshold:.4f}")
        st.caption(f"Model: {bundle['model_name'].replace('_', ' ').title()}")

    train_scaled = bundle["train_scaled"]
    nearest_index = int(np.argmin(np.linalg.norm(train_scaled - scaled, axis=1)))
    reference_path = ROOT / bundle["train_reference_paths"][nearest_index]
    if reference_path.exists():
        with Image.open(reference_path) as source:
            reference = source.convert("RGB").resize((256, 256))
        current = image.resize((256, 256))
        difference = np.abs(
            np.asarray(current, dtype=np.float32)
            - np.asarray(reference, dtype=np.float32)
        ).mean(axis=2).astype(np.uint8)
        st.subheader("Reference comparison")
        ref_col, diff_col = st.columns(2)
        with ref_col:
            st.image(
                reference,
                caption="Closest normal training example",
                use_container_width=True,
            )
        with diff_col:
            st.image(
                difference,
                caption="Pixel difference (illustrative)",
                clamp=True,
                use_container_width=True,
            )
        st.caption(
            "The nearest example and difference image are inspection aids, "
            "not causal explanations."
        )

    st.subheader("Feature deviation cues")
    train_mean = train_scaled.mean(axis=0)
    z_deviation = np.abs(scaled[0] - train_mean)
    names = list(FEATURE_GROUPS)
    values = [
        float(z_deviation[FEATURE_GROUPS[name]].mean()) for name in names
    ]
    st.bar_chart(
        {"cue": names, "deviation": values}, x="cue", y="deviation"
    )
    st.caption(
        "Higher values indicate greater deviation from training-good feature "
        "ranges; lighting and camera changes can affect these cues."
    )

st.divider()
st.subheader("Holdout evaluation")
if metrics_data:
    st.write(
        "Selected using validation macro F1: "
        f"**{metrics_data.get('selected_model', 'unknown')}**"
    )
    st.json(
        {
            name: method.get("holdout")
            for name, method in metrics_data.get("methods", {}).items()
        }
    )
    global_deviation = metrics_data.get("global_feature_deviation_by_label")
    if global_deviation:
        st.subheader("Global feature-deviation summary")
        st.caption(
            "Mean absolute scaled deviation from normal training images, "
            "grouped by holdout label. Descriptive, not causal or model feature importance."
        )
        groups = list(global_deviation["good"])
        st.dataframe(
            {
                "Feature group": groups,
                "Good holdout": [global_deviation["good"][name] for name in groups],
                "Defective holdout": [
                    global_deviation["defective"][name] for name in groups
                ],
            },
            hide_index=True,
            use_container_width=True,
        )
else:
    st.info("Evaluation summary appears here after training.")

st.warning(
    "Educational prototype only. It is not validated for production use. "
    "A person must review each result; false negatives and false alarms are possible."
)

