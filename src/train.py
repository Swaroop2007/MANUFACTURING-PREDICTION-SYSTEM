import json  # Write the final metrics in a machine-readable format.
from pathlib import Path  # Find project files independently of the launch folder.

import joblib  # Save the fitted model bundle for the demo app.
import numpy as np  # Store labels, scores, and feature matrices.
from sklearn.ensemble import IsolationForest  # Fit a second one-class anomaly detector.
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split  # Make repeatable validation and holdout groups.
from sklearn.preprocessing import StandardScaler  # Put feature columns on comparable scales.
from sklearn.svm import OneClassSVM  # Fit the other one-class anomaly detector.

from src.features import FEATURE_GROUPS, extract_paths, image_paths  # Reuse the project's feature extraction and file discovery.

ROOT = Path(__file__).resolve().parents[1]  # Locate the project root from this file.
DATA = ROOT / "data" / "bottle"  # Point to the included Bottle dataset.
ARTIFACTS = ROOT / "artifacts"  # Store metrics and the local model here.
RANDOM_STATE = 42  # Fix random splits and model randomness for repeatability.
HOLDOUT_FRACTION = 0.70  # Reserve this share of labeled images for final evaluation.


def load_test_examples() -> tuple[list[Path], list[int]]:
    """Return test image paths and binary labels based on folder names."""
    paths = []  # Store all labeled test image paths in stable category order.
    labels = []  # Store 0 for good images and 1 for defective images.
    test_dir = DATA / "test"  # Locate the labeled test folders.

    for category_dir in sorted(path for path in test_dir.iterdir() if path.is_dir()):
        label = 0 if category_dir.name.lower() == "good" else 1
        category_paths = image_paths(category_dir)  # Collect images from this category.
        paths.extend(category_paths)
        labels.extend([label] * len(category_paths))

    if len(set(labels)) != 2:
        raise ValueError("Test folders must contain both good and defective images.")
    return paths, labels


def make_models() -> dict:
    """Create the two anomaly detectors with the project's fixed settings."""
    return {
        "isolation_forest": IsolationForest(
            n_estimators=200,
            contamination="auto",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "one_class_svm": OneClassSVM(kernel="rbf", gamma="scale", nu=0.05),
    }


def metrics(y_true: np.ndarray, y_pred: np.ndarray, scores=None) -> dict:
    """Return classification measures for the supplied labels and predictions."""
    # Calculate class-balanced and defect-focused measures for one evaluation split.
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "defect_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "defect_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "defect_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "confusion_matrix_labels_normal_defect": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
    }
    # ROC AUC needs continuous scores and examples of both classes.
    if scores is not None and len(np.unique(y_true)) == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
    else:
        result["roc_auc"] = None
    return result


def choose_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Select the validation threshold that gives the highest macro F1."""
    # Try thresholds just outside the score range and at every observed score.
    candidates = np.unique(
        np.concatenate([[scores.min() - 1e-8], scores, [scores.max() + 1e-8]])
    )
    # Initialize the best result so the first candidate can replace it.
    best_threshold = float(candidates[0])
    best_macro_f1 = -1.0
    best_recall = -1.0
    for threshold in candidates:
        # Predict defective for scores at or above this candidate threshold.
        predictions = (scores >= threshold).astype(int)
        macro_f1 = f1_score(
            y_true, predictions, average="macro", zero_division=0
        )
        defect_recall = recall_score(y_true, predictions, zero_division=0)
        # Prefer higher macro F1; use defect recall to break equal-score ties.
        if (macro_f1, defect_recall) > (best_macro_f1, best_recall):
            best_threshold = float(threshold)
            best_macro_f1 = float(macro_f1)
            best_recall = float(defect_recall)
    return best_threshold, best_macro_f1


def main() -> None:
    """Train, compare, select, and save the Bottle anomaly-screening model."""
    # Learn the normal appearance from the good-only training folder.
    train_good = image_paths(DATA / "train" / "good")
    if len(train_good) < 10:
        raise FileNotFoundError(
            f"Expected normal training images under {DATA / 'train' / 'good'}"
        )

    # Gather paths and binary labels from the named test category folders.
    all_test_paths, all_labels = load_test_examples()

    # Keep validation and holdout stratified so both retain the class proportions.
    val_paths, holdout_paths, y_val, y_holdout = train_test_split(
        all_test_paths,
        all_labels,
        test_size=HOLDOUT_FRACTION,
        random_state=RANDOM_STATE,
        stratify=all_labels,
    )
    # Convert labels to arrays for consistent metric calculations.
    y_val = np.asarray(y_val, dtype=int)
    y_holdout = np.asarray(y_holdout, dtype=int)

    print(f"Normal training images: {len(train_good)}")
    print(f"Validation images: {len(val_paths)}")
    print(f"Holdout images: {len(holdout_paths)}")
    print("Extracting image features...")

    # Convert each image split into the same fixed-length numeric feature rows.
    x_train = extract_paths(train_good)
    x_val = extract_paths(val_paths)
    x_holdout = extract_paths(holdout_paths)

    # Fit scaling only on training data to prevent evaluation-set leakage.
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    x_holdout_scaled = scaler.transform(x_holdout)

    # Define two models that learn a boundary around normal training examples.
    candidates = make_models()  # Create both models with the same saved settings.

    # Create an output structure that records the split design and methods.
    records = {
        "metadata": {
            "task": "image-level good-versus-defective screening",
            "positive_label": "defective",
            "random_state": RANDOM_STATE,
            "training_normal_count": len(train_good),
            "validation_count": len(val_paths),
            "holdout_count": len(holdout_paths),
            "validation_source": "labeled images split from supplied MVTec AD test folders",
            "holdout_source": "separate fixed-seed subset of supplied MVTec AD test folders",
            "threshold_selection": "validation macro F1; ties prefer higher defect recall",
        },
        "methods": {},
    }

    # Establish a naive reference that predicts a defect for every holdout image.
    records["methods"]["always_defective_baseline"] = {
        "threshold": None,
        "validation": None,
        "holdout": metrics(y_holdout, np.ones_like(y_holdout)),
    }

    # Train each detector on normal data, select its threshold on validation only.
    fitted = {}
    for name, estimator in candidates.items():
        estimator.fit(x_train_scaled)  # Learn patterns from normal training images.
        # Negate scores so larger values consistently mean more anomalous.
        val_scores = -estimator.decision_function(x_val_scaled)
        holdout_scores = -estimator.decision_function(x_holdout_scaled)
        # Choose the operating threshold from validation labels, never holdout labels.
        threshold, val_macro_f1 = choose_threshold(y_val, val_scores)

        records["methods"][name] = {
            "threshold": threshold,
            "validation_macro_f1": val_macro_f1,
            "validation": metrics(
                y_val, (val_scores >= threshold).astype(int), val_scores
            ),
            "holdout": metrics(
                y_holdout, (holdout_scores >= threshold).astype(int), holdout_scores
            ),
        }
        fitted[name] = {
            "estimator": estimator,
            "threshold": threshold,
            "validation_macro_f1": val_macro_f1,
        }

    # Measure descriptive feature distances from the average normal training image.
    normal_center = x_train_scaled.mean(axis=0)
    holdout_deviations = np.abs(x_holdout_scaled - normal_center)
    global_deviation = {}
    # Summarize those distances separately for the two holdout classes.
    for label, label_name in ((0, "good"), (1, "defective")):
        indices = np.flatnonzero(y_holdout == label)
        global_deviation[label_name] = {
            group_name: float(
                holdout_deviations[indices, feature_slice].mean()
            )
            for group_name, feature_slice in FEATURE_GROUPS.items()
        }
    records["global_feature_deviation_by_label"] = global_deviation

    # Select the model using validation macro F1, breaking ties by defect recall.
    selected_name = max(
        fitted,
        key=lambda name: (
            fitted[name]["validation_macro_f1"],
            records["methods"][name]["validation"]["defect_recall"],
        ),
    )
    selected = fitted[selected_name]
    # Package everything needed to score new images and show a normal reference.
    bundle = {
        "model_name": selected_name,
        "estimator": selected["estimator"],
        "scaler": scaler,
        "threshold": selected["threshold"],
        "train_scaled": x_train_scaled,
        "train_reference_paths": [
            str(path.relative_to(ROOT)) for path in train_good
        ],
        "feature_version": "v1-1844-features",
    }

    # Ensure the output folder exists before saving the model and evaluation file.
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, ARTIFACTS / "best_model.joblib")  # Save the selected model for app.py.
    records["selected_model"] = selected_name
    records["selection_metric"] = "validation macro F1"
    # Persist split details, thresholds, and metrics for reports and the demo.
    with (ARTIFACTS / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(records, stream, indent=2)

    print("\nHoldout comparison (positive class: defective)")
    for name, entry in records["methods"].items():
        result = entry["holdout"]
        print(
            f"{name:28s} macro-F1={result['macro_f1']:.3f} "
            f"precision={result['defect_precision']:.3f} "
            f"recall={result['defect_recall']:.3f} "
            f"specificity={result['specificity']:.3f} "
            f"balanced-accuracy={result['balanced_accuracy']:.3f} "
            f"ROC-AUC={result['roc_auc']}"
        )
    print(f"\nSelected model: {selected_name}")
    print(f"Saved results to {ARTIFACTS / 'metrics.json'}")


if __name__ == "__main__":
    main()

