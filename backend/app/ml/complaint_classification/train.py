"""Train & compare TF-IDF+LogReg, BiLSTM, and DistilBERT on the 2023 test set."""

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
import seaborn as sns
import torch
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.constants import (
    ARTIFACTS_DIR,
    CLEAN_COMPLAINTS_PATH,
    PRODUCT_GROUPS,
    TARGET_CLASSIFIER_MACRO_F1,
)
from backend.app.ml.complaint_classification.distilbert_model import train_and_predict_distilbert
from backend.app.ml.complaint_classification.evaluate import evaluate_multiclass
from backend.app.ml.complaint_classification.lstm_model import train_and_predict_lstm
from backend.app.ml.complaint_classification.preprocessing import load_classification_splits
from backend.app.ml.complaint_classification.tfidf_model import build_tfidf_classifier, predict_proba_tfidf

MODEL_DIR = ARTIFACTS_DIR / "models" / "complaint_classifier"
REPORT_PATH = ARTIFACTS_DIR / "reports" / "complaint_classification_evaluation.json"
CHART_DIR = ARTIFACTS_DIR / "charts"


def _save_confusion_matrix(cm: list[list[int]], title: str, filename: str) -> str:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm, dtype=float)
    row_sums = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
    norm = arr / row_sums
    short_labels = [lbl.replace("Credit or prepaid card", "Card").replace("Credit reporting", "Credit rpt").replace("Loans and other", "Loans/other") for lbl in PRODUCT_GROUPS]
    plt.figure(figsize=(8.2, 6.2))
    sns.heatmap(norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=short_labels, yticklabels=short_labels)
    plt.title(title, fontweight="bold")
    plt.ylabel("True Product Group")
    plt.xlabel("Predicted Product Group")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    out = CHART_DIR / filename
    plt.savefig(out, dpi=150)
    plt.close()
    return f"artifacts/charts/{filename}"


def _save_comparison_chart(models_metrics: dict[str, Any]) -> str:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    names = list(models_metrics.keys())
    macro_f1 = [models_metrics[n]["macro_f1"] for n in names]
    accuracy = [models_metrics[n]["accuracy"] for n in names]
    x = np.arange(len(names))
    w = 0.35
    plt.figure(figsize=(8, 4.6))
    b1 = plt.bar(x - w / 2, macro_f1, width=w, label="Macro-F1", color="#2A9D8F")
    b2 = plt.bar(x + w / 2, accuracy, width=w, label="Accuracy", color="#1B4965")
    plt.axhline(TARGET_CLASSIFIER_MACRO_F1, color="#E76F51", linestyle="--", label=f"Target Macro-F1 ({TARGET_CLASSIFIER_MACRO_F1})")
    for bars in (b1, b2):
        for bar in bars:
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{bar.get_height():.3f}", ha="center", fontsize=8.5)
    plt.xticks(x, names)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Complaint Classifier Comparison — 2023 Test Set", fontweight="bold")
    plt.legend()
    plt.tight_layout()
    out = CHART_DIR / "09_classifier_comparison.png"
    plt.savefig(out, dpi=150)
    plt.close()
    return "artifacts/charts/09_classifier_comparison.png"


def train_all_classifiers(
    *,
    run_distilbert: bool = True,
    distilbert_epochs: int = 2,
    distilbert_max_len: int | None = None,
    distilbert_max_train_samples: int | None = None,
    lstm_epochs: int = 6,
    mlflow_uri: str | None = None,
) -> dict[str, Any]:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    train_df, test_df = load_classification_splits(str(CLEAN_COMPLAINTS_PATH))
    tr_df, val_df = train_test_split(
        train_df, test_size=0.12, random_state=42, stratify=train_df["label_id"]
    )

    tr_texts = tr_df["narrative"].tolist()
    tr_y = tr_df["label_id"].to_numpy()
    val_texts = val_df["narrative"].tolist()
    val_y = val_df["label_id"].to_numpy()
    full_tr_texts = train_df["narrative"].tolist()
    full_tr_y = train_df["label_id"].to_numpy()
    te_texts = test_df["narrative"].tolist()
    te_y = test_df["label_id"].to_numpy()

    mlruns_dir = PROJECT_ROOT / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = mlflow_uri or f"sqlite:///{(mlruns_dir / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("harbourline_complaint_classification")

    all_metrics: dict[str, Any] = {}
    histories: dict[str, Any] = {}

    # 1. TF-IDF + Logistic Regression baseline
    print("\n[Classifier 1/3] Training TF-IDF + Logistic Regression...")
    with mlflow.start_run(run_name="tfidf_logreg"):
        tfidf_pipe = build_tfidf_classifier()
        tfidf_pipe.fit(full_tr_texts, full_tr_y)
        tfidf_probs = predict_proba_tfidf(tfidf_pipe, te_texts)
        tfidf_metrics = evaluate_multiclass(te_y, tfidf_probs)
        joblib.dump(tfidf_pipe, MODEL_DIR / "tfidf_logreg.joblib")
        mlflow.log_params({"model": "tfidf_logreg", "train_rows": len(train_df), "test_rows": len(test_df)})
        mlflow.log_metrics({
            "test_accuracy": tfidf_metrics["accuracy"],
            "test_macro_f1": tfidf_metrics["macro_f1"],
            "test_weighted_f1": tfidf_metrics["weighted_f1"],
        })
        all_metrics["tfidf_logreg"] = tfidf_metrics
        print(f"  -> TF-IDF+LogReg: acc={tfidf_metrics['accuracy']:.4f} | macro_f1={tfidf_metrics['macro_f1']:.4f}")

    # 2. PyTorch BiLSTM
    print("\n[Classifier 2/3] Training PyTorch BiLSTM...")
    with mlflow.start_run(run_name="pytorch_bilstm"):
        lstm_model, vocab, lstm_probs, lstm_hist = train_and_predict_lstm(
            tr_texts,
            tr_y,
            val_texts,
            val_y,
            te_texts,
            epochs=lstm_epochs,
        )
        lstm_metrics = evaluate_multiclass(te_y, lstm_probs)
        torch.save(
            {"state_dict": lstm_model.state_dict(), "vocab": vocab, "num_classes": len(PRODUCT_GROUPS)},
            MODEL_DIR / "bilstm.pt",
        )
        mlflow.log_params({"model": "pytorch_bilstm", "epochs": lstm_epochs, "vocab_size": len(vocab)})
        mlflow.log_metrics({
            "test_accuracy": lstm_metrics["accuracy"],
            "test_macro_f1": lstm_metrics["macro_f1"],
            "test_weighted_f1": lstm_metrics["weighted_f1"],
        })
        all_metrics["pytorch_bilstm"] = lstm_metrics
        histories["pytorch_bilstm"] = lstm_hist
        print(f"  -> BiLSTM: acc={lstm_metrics['accuracy']:.4f} | macro_f1={lstm_metrics['macro_f1']:.4f}")

    # 3. Fine-tuned DistilBERT
    if run_distilbert:
        print("\n[Classifier 3/3] Fine-tuning DistilBERT...")
        distil_dir = MODEL_DIR / "distilbert"
        has_cuda = torch.cuda.is_available()
        eff_max_len = distilbert_max_len or (192 if has_cuda else 128)
        eff_batch = 16 if has_cuda else 32
        d_tr_texts, d_tr_y = tr_texts, tr_y
        d_val_texts, d_val_y = val_texts, val_y
        cap = distilbert_max_train_samples if distilbert_max_train_samples is not None else (None if has_cuda else 3500)
        if cap is not None and cap < len(tr_texts):
            rng_idx, _ = train_test_split(
                np.arange(len(tr_texts)), train_size=cap, random_state=42, stratify=tr_y
            )
            d_tr_texts = [tr_texts[i] for i in rng_idx]
            d_tr_y = tr_y[rng_idx]
            print(f"  [DistilBERT] CPU mode: stratified train subset={len(d_tr_texts)} rows (full 2023 test={len(te_texts)} rows)")

        with mlflow.start_run(run_name="distilbert_finetuned"):
            distil_probs, distil_hist = train_and_predict_distilbert(
                d_tr_texts,
                d_tr_y,
                d_val_texts,
                d_val_y,
                te_texts,
                save_dir=distil_dir,
                max_len=eff_max_len,
                batch_size=eff_batch,
                epochs=distilbert_epochs,
            )
            distil_metrics = evaluate_multiclass(te_y, distil_probs)
            mlflow.log_params({
                "model": "distilbert-base-uncased",
                "epochs": distilbert_epochs,
                "max_len": eff_max_len,
                "train_samples": len(d_tr_texts),
            })
            mlflow.log_metrics({
                "test_accuracy": distil_metrics["accuracy"],
                "test_macro_f1": distil_metrics["macro_f1"],
                "test_weighted_f1": distil_metrics["weighted_f1"],
            })
            all_metrics["distilbert"] = distil_metrics
            histories["distilbert"] = distil_hist
            print(f"  -> DistilBERT: acc={distil_metrics['accuracy']:.4f} | macro_f1={distil_metrics['macro_f1']:.4f}")

    best_name = max(all_metrics, key=lambda k: all_metrics[k]["macro_f1"])
    best_macro_f1 = all_metrics[best_name]["macro_f1"]
    comparison_chart = _save_comparison_chart(all_metrics)
    cm_chart = _save_confusion_matrix(
        all_metrics[best_name]["confusion_matrix"],
        f"Normalized Confusion Matrix — {best_name} (2023 Test Set)",
        "10_classifier_confusion_matrix.png",
    )

    summary = {
        "best_model": best_name,
        "best_macro_f1": best_macro_f1,
        "target_macro_f1": TARGET_CLASSIFIER_MACRO_F1,
        "meets_target": best_macro_f1 >= TARGET_CLASSIFIER_MACRO_F1,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "comparison_chart": comparison_chart,
        "confusion_matrix_chart": cm_chart,
        "mlflow_tracking_uri": tracking_uri,
        "mlflow_experiment": "harbourline_complaint_classification",
        "models": all_metrics,
        "histories": histories,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\n[Classifier] BEST={best_name} | macro_f1={best_macro_f1:.4f} | "
        f"target>={TARGET_CLASSIFIER_MACRO_F1}: {best_macro_f1 >= TARGET_CLASSIFIER_MACRO_F1}"
    )
    return summary


if __name__ == "__main__":
    train_all_classifiers()
