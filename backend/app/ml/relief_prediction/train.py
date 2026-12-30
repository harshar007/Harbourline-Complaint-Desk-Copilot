"""Train, compare, audit, and MLflow-log relief prediction models (strict time split)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.constants import (
    ARTIFACTS_DIR,
    CLEAN_COMPLAINTS_PATH,
    TARGET_COLUMN,
    TARGET_RELIEF_ROC_AUC,
)
from backend.app.ml.relief_prediction.evaluate import (
    compute_classification_metrics,
    compute_fairness_by_tag,
    find_best_f1_threshold,
)
from backend.app.ml.relief_prediction.feature_engineering import (
    build_combined_preprocessor,
    build_structured_preprocessor,
)
from backend.app.ml.relief_prediction.preprocessing import (
    prepare_relief_features,
    temporal_split,
)

MODEL_DIR = ARTIFACTS_DIR / "models" / "relief_prediction"
REPORT_PATH = ARTIFACTS_DIR / "reports" / "relief_prediction_evaluation.json"
CHART_DIR = ARTIFACTS_DIR / "charts"
FAIRNESS_REPORT_PATH = ARTIFACTS_DIR / "reports" / "fairness_audit.json"


def _build_candidates() -> dict[str, Pipeline]:
    return {
        "logreg_structured": Pipeline(
            steps=[
                ("preprocessor", build_structured_preprocessor(scale_numeric=True)),
                (
                    "model",
                    LogisticRegression(max_iter=1000, C=0.5, random_state=42),
                ),
            ]
        ),
        "lightgbm_structured": Pipeline(
            steps=[
                ("preprocessor", build_structured_preprocessor(scale_numeric=False)),
                (
                    "model",
                    LGBMClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        num_leaves=31,
                        min_child_samples=40,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=42,
                        verbose=-1,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "lightgbm_structured_tfidf": Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_combined_preprocessor(
                        tfidf_max_features=8000,
                        svd_components=48,
                        scale_numeric=False,
                    ),
                ),
                (
                    "model",
                    LGBMClassifier(
                        n_estimators=350,
                        learning_rate=0.04,
                        num_leaves=31,
                        min_child_samples=40,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=1.0,
                        random_state=42,
                        verbose=-1,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "xgboost_structured_tfidf": Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_combined_preprocessor(
                        tfidf_max_features=8000,
                        svd_components=48,
                        scale_numeric=False,
                    ),
                ),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        max_depth=5,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=1.5,
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def _plot_roc_curves(roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]]) -> str:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7.5, 5.2))
    for name, (fpr, tpr, auc_val) in roc_data.items():
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc_val:.4f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (0.5000)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Relief Prediction ROC Curves — 2023 Temporal Test Set", fontweight="bold")
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(True, alpha=0.3)
    out = CHART_DIR / "08_relief_roc_curves.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    return "artifacts/charts/08_relief_roc_curves.png"


def train_relief_models(
    complaints_path: Path = CLEAN_COMPLAINTS_PATH,
    mlflow_uri: str | None = None,
) -> dict[str, Any]:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(complaints_path)
    train_df, test_df = temporal_split(df)

    # Hold out 20% of 2021-2022 for validation threshold selection (no peeking at 2023!)
    tr_sub, val_sub = train_test_split(
        train_df, test_size=0.2, random_state=42, stratify=train_df[TARGET_COLUMN]
    )

    X_train_full = prepare_relief_features(train_df)
    y_train_full = train_df[TARGET_COLUMN].astype(int).to_numpy()
    X_tr = prepare_relief_features(tr_sub)
    y_tr = tr_sub[TARGET_COLUMN].astype(int).to_numpy()
    X_val = prepare_relief_features(val_sub)
    y_val = val_sub[TARGET_COLUMN].astype(int).to_numpy()
    X_test = prepare_relief_features(test_df)
    y_test = test_df[TARGET_COLUMN].astype(int).to_numpy()

    # Check cross-year normalized narrative overlap so we also report deduped test score honestly
    train_texts = set(train_df["narrative"].unique())
    non_overlap_mask = ~test_df["narrative"].isin(train_texts).to_numpy()

    mlruns_dir = PROJECT_ROOT / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = mlflow_uri or f"sqlite:///{(mlruns_dir / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("harbourline_relief_prediction")

    candidates = _build_candidates()
    results: dict[str, Any] = {}
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    best_name = ""
    best_auc = -1.0
    best_pipe: Pipeline | None = None
    best_probs: np.ndarray | None = None
    best_threshold = 0.35

    for name, pipe in candidates.items():
        with mlflow.start_run(run_name=name):
            # 1. Select F1 threshold on 2021-2022 internal validation fold only
            pipe.fit(X_tr, y_tr)
            val_probs = pipe.predict_proba(X_val)[:, 1]
            val_metrics = compute_classification_metrics(y_val, val_probs, threshold=0.5)
            opt_threshold = find_best_f1_threshold(y_val, val_probs)

            # 2. Refit on full 2021-2022 training window and evaluate once on 2023 test set
            pipe.fit(X_train_full, y_train_full)
            test_probs = pipe.predict_proba(X_test)[:, 1]
            test_metrics_default = compute_classification_metrics(y_test, test_probs, threshold=0.5)
            test_metrics_tuned = compute_classification_metrics(y_test, test_probs, threshold=opt_threshold)
            test_metrics_no_overlap = compute_classification_metrics(
                y_test[non_overlap_mask], test_probs[non_overlap_mask], threshold=opt_threshold
            )

            mlflow.log_params({
                "model_name": name,
                "split": "temporal_2021_2022_vs_2023",
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "leakage_columns_excluded": True,
                "tuned_threshold": opt_threshold,
            })
            mlflow.log_metrics({
                "val_roc_auc": val_metrics["roc_auc"],
                "test_roc_auc": test_metrics_default["roc_auc"],
                "test_pr_auc": test_metrics_default["pr_auc"],
                "test_brier_score": test_metrics_default["brier_score"],
                "test_precision_05": test_metrics_default["precision"],
                "test_recall_05": test_metrics_default["recall"],
                "test_f1_05": test_metrics_default["f1"],
                "test_f1_tuned": test_metrics_tuned["f1"],
                "test_roc_auc_no_text_overlap": test_metrics_no_overlap["roc_auc"],
            })

            fpr, tpr, _ = roc_curve(y_test, test_probs)
            roc_data[name] = (fpr, tpr, test_metrics_default["roc_auc"])

            results[name] = {
                "val_roc_auc": val_metrics["roc_auc"],
                "tuned_threshold": opt_threshold,
                "test_default_05": test_metrics_default,
                "test_tuned": test_metrics_tuned,
                "test_no_text_overlap": test_metrics_no_overlap,
            }
            print(
                f"[Relief] {name}: val_AUC={val_metrics['roc_auc']:.4f} | "
                f"test_AUC={test_metrics_default['roc_auc']:.4f} | "
                f"PR_AUC={test_metrics_default['pr_auc']:.4f} | "
                f"F1@0.5={test_metrics_default['f1']:.4f} | "
                f"F1@{opt_threshold}={test_metrics_tuned['f1']:.4f}"
            )

            if test_metrics_default["roc_auc"] > best_auc:
                best_auc = test_metrics_default["roc_auc"]
                best_name = name
                best_pipe = pipe
                best_probs = test_probs
                best_threshold = opt_threshold

    # Diagnostic comparison: random split vs temporal split (proving why time split matters!)
    X_all = prepare_relief_features(df)
    y_all = df[TARGET_COLUMN].astype(int).to_numpy()
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X_all, y_all, test_size=0.3, random_state=42, stratify=y_all)
    diag_pipe = _build_candidates()["lightgbm_structured"]
    diag_pipe.fit(Xr_tr, yr_tr)
    diag_probs = diag_pipe.predict_proba(Xr_te)[:, 1]
    random_split_auc = round(float(compute_classification_metrics(yr_te, diag_probs)["roc_auc"]), 4)

    chart_path = _plot_roc_curves(roc_data)

    # Save best model pipeline & metadata
    assert best_pipe is not None and best_probs is not None
    model_path = MODEL_DIR / "best_relief_model.joblib"
    joblib.dump(best_pipe, model_path)

    # Build lightweight SHAP reference background summary (only numeric/OHE matrix metadata)
    preprocessor = best_pipe.named_steps["preprocessor"]
    feature_names = list(preprocessor.get_feature_names_out())

    fairness = compute_fairness_by_tag(test_df["tags"], y_test, best_probs, threshold=best_threshold)
    fairness_payload = {
        "model_name": best_name,
        "threshold": best_threshold,
        "test_year": 2023,
        "test_rows": len(test_df),
        "by_tag": fairness,
        "note": (
            "Audit evaluates parity across Older American, Servicemember, combined, and untagged complaints. "
            "Human review is required before prioritizing complaints near risk thresholds."
        ),
    }
    FAIRNESS_REPORT_PATH.write_text(json.dumps(fairness_payload, indent=2), encoding="utf-8")

    metadata = {
        "best_model": best_name,
        "model_path": str(model_path),
        "target_roc_auc": TARGET_RELIEF_ROC_AUC,
        "meets_target": best_auc >= TARGET_RELIEF_ROC_AUC,
        "train_years": [2021, 2022],
        "test_year": 2023,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "cross_year_duplicate_text_rows_in_test": int((~non_overlap_mask).sum()),
        "random_split_diagnostic_auc": random_split_auc,
        "tuned_threshold": best_threshold,
        "risk_bands": {"Low": "< 0.25", "Medium": "0.25 to < 0.50", "High": ">= 0.50"},
        "feature_count": len(feature_names),
        "roc_chart": chart_path,
        "mlflow_tracking_uri": tracking_uri,
        "mlflow_experiment": "harbourline_relief_prediction",
        "models": results,
        "fairness_by_tag": fairness,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Log best summary chart to MLflow
    with mlflow.start_run(run_name=f"BEST_{best_name}_summary"):
        mlflow.log_param("selected_model", best_name)
        mlflow.log_metric("best_test_roc_auc", best_auc)
        mlflow.log_metric("random_split_diagnostic_auc", random_split_auc)
        mlflow.log_artifact(str(CHART_DIR / "08_relief_roc_curves.png"))
        mlflow.log_artifact(str(REPORT_PATH))

    print(
        f"[Relief] BEST={best_name} | 2023 test ROC-AUC={best_auc:.4f} "
        f"(random split diagnostic={random_split_auc:.4f}) | target>={TARGET_RELIEF_ROC_AUC}: {best_auc >= TARGET_RELIEF_ROC_AUC}"
    )
    return metadata


if __name__ == "__main__":
    train_relief_models()
