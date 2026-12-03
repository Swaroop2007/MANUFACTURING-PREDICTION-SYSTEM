from pathlib import Path  # Build portable paths for folders and image files.

import numpy as np  # Store image pixels and calculate numeric features.
from PIL import Image  # Open images and resize/convert them consistently.

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}  # Formats accepted by the data scan.

FEATURE_GROUPS = {
    "Grayscale appearance": slice(0, 1024),  # 32 x 32 gray pixels.
    "RGB appearance": slice(1024, 1792),  # 16 x 16 x 3 color pixels.
    "Color and intensity statistics": slice(1792, 1840),  # Histograms and channel summaries.
    "Edge and texture statistics": slice(1840, 1844),  # Four image-gradient summaries.
}


def image_features(image: Image.Image) -> np.ndarray:
    """Create a fixed-size feature vector for one bottle image."""
    rgb = image.convert("RGB")  # Normalize every input to three color channels.
    gray = rgb.convert("L")  # Create a grayscale view for shape and brightness cues.

    # Shrink grayscale pixels to a compact representation of overall bottle appearance.
    gray_pixels = (
        np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
        .reshape(-1) / 255.0
    )
    # Keep a small color thumbnail so coarse tint and color placement are represented.
    rgb_pixels = (
        np.asarray(rgb.resize((16, 16), Image.Resampling.LANCZOS), dtype=np.float32)
        .reshape(-1) / 255.0
    )

    # Use a medium gray image for histograms and gradient calculations.
    gray_array = np.asarray(
        gray.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float32
    ) / 255.0
    # Use a matching RGB image for color-distribution summaries.
    rgb_array = np.asarray(
        rgb.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float32
    ) / 255.0

    # Summarize grayscale brightness with sixteen normalized histogram bins.
    histograms = [
        np.histogram(gray_array, bins=16, range=(0, 1), density=True)[0]
    ]
    for channel in range(3):
        # Add an eight-bin color histogram for each red, green, and blue channel.
        histograms.append(
            np.histogram(
                rgb_array[:, :, channel], bins=8, range=(0, 1), density=True
            )[0]
        )

    # Join histogram, per-channel mean/spread, and grayscale mean/spread into one group.
    intensity_stats = np.concatenate(
        [
            np.concatenate(
                [np.asarray(histogram, dtype=np.float32) for histogram in histograms]
            ),
            rgb_array.mean(axis=(0, 1)),
            rgb_array.std(axis=(0, 1)),
            np.asarray([gray_array.mean(), gray_array.std()], dtype=np.float32),
        ]
    )

    # Estimate horizontal and vertical brightness changes across the image.
    grad_y, grad_x = np.gradient(gray_array)
    # Store average and variability of those changes as simple texture cues.
    texture_stats = np.asarray(
        [grad_x.mean(), grad_y.mean(), grad_x.std(), grad_y.std()],
        dtype=np.float32,
    )

    # Combine all feature groups and use a consistent 32-bit numeric type.
    vector = np.concatenate(
        [gray_pixels, rgb_pixels, intensity_stats, texture_stats]
    ).astype(np.float32)
    # Fail early if later edits change the expected feature layout.
    if vector.size != 1844:
        raise ValueError(f"Expected 1844 features, got {vector.size}")
    return vector


def extract_paths(paths: list[Path]) -> np.ndarray:
    rows = []  # Collect one feature vector per image.
    for path in paths:
        # Open each image safely and calculate its feature row.
        with Image.open(path) as image:
            rows.append(image_features(image))
    # Prevent a downstream model error when the folder contains no images.
    if not rows:
        raise ValueError("No image paths were provided.")
    return np.vstack(rows)  # Turn the rows into a samples-by-features matrix.


def image_paths(folder: Path) -> list[Path]:
    # Recursively find supported images and sort them for repeatable processing.
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

