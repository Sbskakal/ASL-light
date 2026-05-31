"""
Training metrics: accuracy, confusion matrix, per-class F1 scores.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score,
    top_k_accuracy_score,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    cm = confusion_matrix(y_true, y_pred)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "top3_accuracy": float(top_k_accuracy_score(y_true, y_pred_proba(y_true, y_pred))),
        "confusion_matrix": cm,
        "per_class": classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
        ),
    }


def y_pred_proba(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Convert hard predictions to pseudo-probabilities for top-k.
    Places 1.0 on the predicted class for each sample."""
    n = len(y_pred)
    n_classes = len(np.unique(y_true))
    proba = np.zeros((n, n_classes), dtype=np.float32)
    proba[np.arange(n), y_pred] = 1.0
    return proba
