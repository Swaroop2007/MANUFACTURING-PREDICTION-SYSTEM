from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

FEATURE_GROUPS = {
    "Grayscale appearance": slice(0, 1024),
    "RGB appearance": slice(1024, 1792),
    "Color and intensity statistics": slice(1792, 1840),
    "Edge and texture statistics": slice(1840, 1844),
}


def image_features(image: Image.Image) -> np.ndarray:
    """Create a fixed-size feature vector for one bottle image."""
    rgb = image.convert("RGB")
    gray = rgb.convert("L")

    gray_pixels = (
        np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
        .reshape(-1) / 255.0
    )
    rgb_pixels = (
        np.asarray(rgb.resize((16, 16), Image.Resampling.LANCZOS), dtype=np.float32)
        .reshape(-1) / 255.0
    )

    gray_array = np.asarray(
        gray.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float32
    ) / 255.0
    rgb_array = np.asarray(
        rgb.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float32
    ) / 255.0

    histograms = [
        np.histogram(gray_array, bins=16, range=(0, 1), density=True)[0]
    ]
    for channel in range(3):
        histograms.append(
            np.histogram(
                rgb_array[:, :, channel], bins=8, range=(0, 1), density=True
            )[0]
        )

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

    grad_y, grad_x = np.gradient(gray_array)
    texture_stats = np.asarray(
        [grad_x.mean(), grad_y.mean(), grad_x.std(), grad_y.std()],
        dtype=np.float32,
    )

    vector = np.concatenate(
        [gray_pixels, rgb_pixels, intensity_stats, texture_stats]
    ).astype(np.float32)
    if vector.size != 1844:
        raise ValueError(f"Expected 1844 features, got {vector.size}")
    return vector


def extract_paths(paths: list[Path]) -> np.ndarray:
    rows = []
    for path in paths:
        with Image.open(path) as image:
            rows.append(image_features(image))
    if not rows:
        raise ValueError("No image paths were provided.")
    return np.vstack(rows)


def image_paths(folder: Path) -> list[Path]:
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

