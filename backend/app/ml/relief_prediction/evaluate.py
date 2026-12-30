"""Evaluation metrics and fairness audits for relief prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute ROC-AUC, PR-AUC, precision, recall, F1, Brier score, and confusion matrix."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "positive_rate_actual": round(float(y_true.mean()), 4),
        "positive_rate_predicted": round(float(y_pred.mean()), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def compute_fairness_by_tag(
    tags: pd.Series,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.35,
) -> list[dict[str, Any]]:
    """Audit model performance and error rates across Older American and Servicemember tags."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tag_vals = tags.fillna("None").astype(str).to_numpy()

    rows: list[dict[str, Any]] = []
    for tag in sorted(set(tag_vals)):
        mask = tag_vals == tag
        n = int(mask.sum())
        if n == 0:
            continue
        yt = y_true[mask]
        yp = y_prob[mask]
        yd = y_pred[mask]
        auc = round(float(roc_auc_score(yt, yp)), 4) if len(set(yt)) > 1 else None
        tn, fp, fn, tp = confusion_matrix(yt, yd, labels=[0, 1]).ravel()
        tpr = round(float(tp / (tp + fn)), 4) if (tp + fn) > 0 else None
        fpr = round(float(fp / (fp + tn)), 4) if (fp + tn) > 0 else None
        rows.append(
            {
                "tag": tag,
                "count": n,
                "actual_relief_rate": round(float(yt.mean()), 4),
                "mean_predicted_prob": round(float(yp.mean()), 4),
                "predicted_positive_rate": round(float(yd.mean()), 4),
                "roc_auc": auc,
                "tpr": tpr,
                "fpr": fpr,
            }
        )
    return rows


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Choose optimal binary threshold on validation probabilities."""
    best_t = 0.35
    best_f1 = -1.0
    for t in np.linspace(0.15, 0.70, 56):
        score = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return round(best_t, 2)
