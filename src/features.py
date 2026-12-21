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

GRAY_PIXEL_SIZE = (32, 32)  # Compact grayscale thumbnail dimensions.
RGB_PIXEL_SIZE = (16, 16)  # Compact color thumbnail dimensions.
SUMMARY_SIZE = (64, 64)  # Shared size used for histograms and texture summaries.


def _resize_array(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """Resize an image and return pixel values between zero and one."""
    resized = image.resize(size, Image.Resampling.LANCZOS)  # Smoothly resize the image.
    return np.asarray(resized, dtype=np.float32) / 255.0  # Convert bytes to normalized numbers.


def _resize_flat_pixels(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """Return a flattened, normalized thumbnail as one feature group."""
    pixels = _resize_array(image, size)  # Reuse the shared resize and normalization steps.
    return pixels.reshape(-1)  # Flatten rows and columns into one vector.


def _histogram(values: np.ndarray, bins: int) -> np.ndarray:
    """Summarize normalized pixel values with a fixed-width histogram."""
    counts = np.histogram(values, bins=bins, range=(0, 1), density=True)[0]
    return counts.astype(np.float32)  # Match the rest of the feature vector's data type.


def image_features(image: Image.Image) -> np.ndarray:
    """Create a fixed-size feature vector for one bottle image."""
    rgb = image.convert("RGB")  # Normalize every input to three color channels.
    gray = rgb.convert("L")  # Create a grayscale view for shape and brightness cues.

    # Shrink grayscale pixels to a compact representation of overall bottle appearance.
    gray_pixels = _resize_flat_pixels(gray, GRAY_PIXEL_SIZE)
    # Keep a small color thumbnail so coarse tint and color placement are represented.
    rgb_pixels = _resize_flat_pixels(rgb, RGB_PIXEL_SIZE)

    # Use a medium gray image for histograms and gradient calculations.
    gray_array = _resize_array(gray, SUMMARY_SIZE)
    # Use a matching RGB image for color-distribution summaries.
    rgb_array = _resize_array(rgb, SUMMARY_SIZE)

    # Summarize grayscale brightness with sixteen normalized histogram bins.
    histograms = [_histogram(gray_array, bins=16)]
    for channel in range(3):
        # Add an eight-bin color histogram for each red, green, and blue channel.
        channel_pixels = rgb_array[:, :, channel]
        histograms.append(_histogram(channel_pixels, bins=8))

    # Join histogram, per-channel mean/spread, and grayscale mean/spread into one group.
    histogram_features = np.concatenate(histograms)
    channel_means = rgb_array.mean(axis=(0, 1))
    channel_spreads = rgb_array.std(axis=(0, 1))
    gray_summary = np.asarray([gray_array.mean(), gray_array.std()], dtype=np.float32)
    intensity_stats = np.concatenate(
        [
            histogram_features,
            channel_means,
            channel_spreads,
            gray_summary,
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
    # Combine the four groups in the same order recorded in FEATURE_GROUPS.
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

