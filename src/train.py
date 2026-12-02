import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from src.features import FEATURE_GROUPS, extract_paths, image_paths

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bottle"
ARTIFACTS = ROOT / "artifacts"
RANDOM_STATE = 42


def metrics(y_true: np.ndarray, y_pred: np.ndarray, scores=None) -> dict:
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
    if scores is not None and len(np.unique(y_true)) == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
    else:
        result["roc_auc"] = None
    return result


def choose_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    candidates = np.unique(
        np.concatenate([[scores.min() - 1e-8], scores, [scores.max() + 1e-8]])
    )
    best_threshold = float(candidates[0])
    best_macro_f1 = -1.0
    best_recall = -1.0
    for threshold in candidates:
        predictions = (scores >= threshold).astype(int)
        macro_f1 = f1_score(
            y_true, predictions, average="macro", zero_division=0
        )
        defect_recall = recall_score(y_true, predictions, zero_division=0)
        if (macro_f1, defect_recall) > (best_macro_f1, best_recall):
            best_threshold = float(threshold)
            best_macro_f1 = float(macro_f1)
            best_recall = float(defect_recall)
    return best_threshold, best_macro_f1


def main() -> None:
    train_good = image_paths(DATA / "train" / "good")
    if len(train_good) < 10:
        raise FileNotFoundError(
            f"Expected normal training images under {DATA / 'train' / 'good'}"
        )

    all_test_paths = []
    all_labels = []
    for category_dir in sorted(
        path for path in (DATA / "test").iterdir() if path.is_dir()
    ):
        label = 0 if category_dir.name.lower() == "good" else 1
        for path in image_paths(category_dir):
            all_test_paths.append(path)
            all_labels.append(label)
    if len(set(all_labels)) != 2:
        raise ValueError("Test folders must contain both good and defective images.")

    val_paths, holdout_paths, y_val, y_holdout = train_test_split(
        all_test_paths,
        all_labels,
        test_size=0.70,
        random_state=RANDOM_STATE,
        stratify=all_labels,
    )
    y_val = np.asarray(y_val, dtype=int)
    y_holdout = np.asarray(y_holdout, dtype=int)

    print(f"Normal training images: {len(train_good)}")
    print(f"Validation images: {len(val_paths)}")
    print(f"Holdout images: {len(holdout_paths)}")
    print("Extracting image features...")

    x_train = extract_paths(train_good)
    x_val = extract_paths(val_paths)
    x_holdout = extract_paths(holdout_paths)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    x_holdout_scaled = scaler.transform(x_holdout)

    candidates = {
        "isolation_forest": IsolationForest(
            n_estimators=200,
            contamination="auto",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "one_class_svm": OneClassSVM(kernel="rbf", gamma="scale", nu=0.05),
    }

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

    records["methods"]["always_defective_baseline"] = {
        "threshold": None,
        "validation": None,
        "holdout": metrics(y_holdout, np.ones_like(y_holdout)),
    }

    fitted = {}
    for name, estimator in candidates.items():
        estimator.fit(x_train_scaled)
        val_scores = -estimator.decision_function(x_val_scaled)
        holdout_scores = -estimator.decision_function(x_holdout_scaled)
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

    normal_center = x_train_scaled.mean(axis=0)
    holdout_deviations = np.abs(x_holdout_scaled - normal_center)
    global_deviation = {}
    for label, label_name in ((0, "good"), (1, "defective")):
        indices = np.flatnonzero(y_holdout == label)
        global_deviation[label_name] = {
            group_name: float(
                holdout_deviations[indices, feature_slice].mean()
            )
            for group_name, feature_slice in FEATURE_GROUPS.items()
        }
    records["global_feature_deviation_by_label"] = global_deviation

    selected_name = max(
        fitted,
        key=lambda name: (
            fitted[name]["validation_macro_f1"],
            records["methods"][name]["validation"]["defect_recall"],
        ),
    )
    selected = fitted[selected_name]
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

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, ARTIFACTS / "best_model.joblib")
    records["selected_model"] = selected_name
    records["selection_metric"] = "validation macro F1"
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

