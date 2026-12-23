"""Choose a bottle image and show its saved-model screening result."""

from pathlib import Path
from tkinter import Tk, filedialog, messagebox

import joblib
from PIL import Image

from src.features import image_features

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "best_model.joblib"


def predict_image(image_path: Path) -> tuple[str, float, float]:
    """Return the prediction, anomaly score, and saved decision threshold."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Train the model first by running: python -m src.train")

    # Load the model, scaler, and threshold created by src.train.
    bundle = joblib.load(MODEL_PATH)
    # Open the selected file and use the same color format as training.
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    # Turn the image into model features and apply the saved training scaler.
    features = image_features(image).reshape(1, -1)
    scaled_features = bundle["scaler"].transform(features)
    # Convert the model score into the project's anomaly-score direction.
    score = float(-bundle["estimator"].decision_function(scaled_features)[0])
    threshold = float(bundle["threshold"])
    if score >= threshold:
        result = "Potentially defective - please review"
    else:
        result = "Similar to normal training images"
    return result, score, threshold


def main() -> None:
    """Open a native file picker, score one image, and show the result."""
    window = Tk()
    window.withdraw()
    # Let the user choose an image with the regular Windows file picker.
    image_name = filedialog.askopenfilename(
        title="Choose a bottle image",
        filetypes=[
            ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
            ("All files", "*.*"),
        ],
    )

    if not image_name:
        # Closing the picker without choosing a file ends the program safely.
        print("No image selected.")
        window.destroy()
        return

    image_path = Path(image_name)
    # Show a readable popup if the model is missing or the image cannot be opened.
    try:
        result, score, threshold = predict_image(image_path)
    except Exception as error:
        messagebox.showerror("Bottle image check", str(error), parent=window)
        window.destroy()
        return

    # Put the prediction and the values behind it into one simple result message.
    message = (
        f"Image: {image_path.name}\n"
        f"Result: {result}\n"
        f"Anomaly score: {score:.4f}\n"
        f"Decision threshold: {threshold:.4f}\n\n"
        "A person should review the image before making a quality decision."
    )
    print(message)
    messagebox.showinfo("Bottle image check", message, parent=window)
    window.destroy()


if __name__ == "__main__":
    main()
