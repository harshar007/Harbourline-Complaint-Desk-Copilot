"""Evaluation helpers for multi-class complaint classification."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from backend.app.core.constants import PRODUCT_GROUPS


def evaluate_multiclass(y_true: np.ndarray, y_probs: np.ndarray) -> dict[str, Any]:
    """Compute accuracy, macro-F1, weighted-F1, per-class metrics, and confusion matrix."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.argmax(y_probs, axis=1)
    report = classification_report(
        y_true,
        y_pred,
        target_names=list(PRODUCT_GROUPS),
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": round(float(report[label]["precision"]), 4),
            "recall": round(float(report[label]["recall"]), 4),
            "f1": round(float(report[label]["f1-score"]), 4),
            "support": int(report[label]["support"]),
        }
        for label in PRODUCT_GROUPS
    }
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(PRODUCT_GROUPS)))).tolist(),
        "labels": list(PRODUCT_GROUPS),
    }
