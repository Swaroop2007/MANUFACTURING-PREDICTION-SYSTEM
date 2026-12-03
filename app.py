import json  # Read the metrics file produced by model training.
from io import BytesIO  # Turn uploaded bytes into an in-memory image stream.
from pathlib import Path  # Resolve model and metrics files from the app folder.

import joblib  # Load the saved estimator, scaler, and threshold.
import numpy as np  # Calculate nearest references and pixel differences.
import streamlit as st  # Build the interactive local demo page.
from PIL import Image  # Decode and resize uploaded bottle images.

from src.features import FEATURE_GROUPS, image_features  # Apply the same feature recipe used during training.

ROOT = Path(__file__).resolve().parent  # Locate the project folder from this script.
MODEL_PATH = ROOT / "artifacts" / "best_model.joblib"  # Path to the trained model bundle.
METRICS_PATH = ROOT / "artifacts" / "metrics.json"  # Path to the saved evaluation results.

st.set_page_config(page_title="Bottle Defect Screening", page_icon="🧪", layout="wide")  # Configure the page before rendering widgets.
st.title("Manufacturing Quality Prediction System")  # Show the project name at the top.
st.caption("MVTec AD Bottle image-level defect-screening prototype")  # State the demo scope.

# Do not load or score images until training has created the model file.
if not MODEL_PATH.exists():
    st.warning("Train the models first by running: python -m src.train")
    st.stop()

# Restore the selected model and its preprocessing information from disk.
bundle = joblib.load(MODEL_PATH)
# Read evaluation results when available so the demo can show holdout metrics.
metrics_data = (
    json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    if METRICS_PATH.exists()
    else {}
)
# Provide the image-upload control and restrict it to supported image formats.
uploaded = st.file_uploader(
    "Choose a bottle image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
)

if uploaded is not None:
    # Decode the upload and normalize its color channels.
    image = Image.open(BytesIO(uploaded.getvalue())).convert("RGB")
    # Create the same feature row and apply the scaler fitted on training images.
    vector = image_features(image).reshape(1, -1)
    scaled = bundle["scaler"].transform(vector)
    # Convert the estimator's decision score into an anomaly score.
    anomaly_score = float(-bundle["estimator"].decision_function(scaled)[0])
    threshold = float(bundle["threshold"])  # Reuse the threshold selected during validation.
    defective = anomaly_score >= threshold  # Flag images whose score reaches the threshold.

    # Arrange the uploaded image and prediction information side by side.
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

    # Compare the upload with saved normal-training feature vectors.
    train_scaled = bundle["train_scaled"]
    # Find the training vector with the smallest Euclidean distance to the upload.
    nearest_index = int(np.argmin(np.linalg.norm(train_scaled - scaled, axis=1)))
    reference_path = ROOT / bundle["train_reference_paths"][nearest_index]
    # Show the visual reference only when the stored file is available locally.
    if reference_path.exists():
        with Image.open(reference_path) as source:
            reference = source.convert("RGB").resize((256, 256))
        current = image.resize((256, 256))
        # Build a simple pixel-by-pixel difference image for visual inspection.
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

    # Summarize how far each feature group is from the normal training mean.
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

# Separate the uploaded-image view from the saved benchmark results.
st.divider()
st.subheader("Holdout evaluation")
if metrics_data:  # Show evaluation details when training has produced them.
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
    # Read optional class-level feature summaries from the metrics file.
    global_deviation = metrics_data.get("global_feature_deviation_by_label")
    if global_deviation:
        st.subheader("Global feature-deviation summary")
        st.caption(
            "Mean absolute scaled deviation from normal training images, "
            "grouped by holdout label. Descriptive, not causal or model feature importance."
        )
        # Use the saved feature names to build comparable good/defect columns.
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
    # Explain why the evaluation panel is empty before model training.
    st.info("Evaluation summary appears here after training.")

# Keep the prototype's human-review and production limits visible in the app.
st.warning(
    "Educational prototype only. It is not validated for production use. "
    "A person must review each result; false negatives and false alarms are possible."
)

