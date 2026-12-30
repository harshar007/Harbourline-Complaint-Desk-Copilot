"""Runtime inference service for the best trained complaint classifier."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from backend.app.core.constants import ARTIFACTS_DIR, PRODUCT_GROUPS
from backend.app.core.exceptions import ArtifactMissingError
from backend.app.ml.complaint_classification.lstm_model import BiLSTMClassifier, encode_texts
from backend.app.ml.complaint_classification.preprocessing import ID_TO_LABEL

DEFAULT_MODEL_DIR = ARTIFACTS_DIR / "models" / "complaint_classifier"


class ComplaintClassifier:
    """Loads best-scoring classifier (DistilBERT, BiLSTM, or TF-IDF+LogReg)."""

    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR) -> None:
        self.model_dir = model_dir
        meta_path = model_dir / "metadata.json"
        if not meta_path.exists():
            raise ArtifactMissingError(
                f"Complaint classifier metadata not found at {meta_path}. Run training first."
            )
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.best_model_name = self.metadata["best_model"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._tfidf = None
        self._bilstm = None
        self._vocab = None
        self._hf_tokenizer = None
        self._hf_model = None

        if self.best_model_name == "distilbert" and (model_dir / "distilbert").is_dir():
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            distil_dir = model_dir / "distilbert"
            self._hf_tokenizer = AutoTokenizer.from_pretrained(distil_dir)
            self._hf_model = AutoModelForSequenceClassification.from_pretrained(distil_dir).to(self.device)
            self._hf_model.eval()
        elif self.best_model_name == "pytorch_bilstm" and (model_dir / "bilstm.pt").is_file():
            ckpt = torch.load(model_dir / "bilstm.pt", map_location=self.device, weights_only=False)
            self._vocab = ckpt["vocab"]
            self._bilstm = BiLSTMClassifier(vocab_size=len(self._vocab), num_classes=ckpt["num_classes"]).to(self.device)
            self._bilstm.load_state_dict(ckpt["state_dict"])
            self._bilstm.eval()
        elif (model_dir / "tfidf_logreg.joblib").is_file():
            self._tfidf = joblib.load(model_dir / "tfidf_logreg.joblib")
            self.best_model_name = "tfidf_logreg"
        else:
            raise ArtifactMissingError(f"No usable classifier checkpoint found in {model_dir}")

    def predict_proba(self, text: str) -> np.ndarray:
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("Complaint text must not be empty.")

        if self._hf_model is not None and self._hf_tokenizer is not None:
            enc = self._hf_tokenizer(
                clean_text, truncation=True, padding=True, max_length=192, return_tensors="pt"
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                logits = self._hf_model(**enc).logits
                return torch.softmax(logits.float(), dim=1).cpu().numpy()[0]

        if self._bilstm is not None and self._vocab is not None:
            arr = encode_texts([clean_text], self._vocab, max_len=200)
            tensor = torch.from_numpy(arr).to(self.device)
            with torch.no_grad():
                logits = self._bilstm(tensor)
                return torch.softmax(logits, dim=1).cpu().numpy()[0]

        assert self._tfidf is not None
        return np.asarray(self._tfidf.predict_proba([clean_text])[0], dtype=float)

    def classify(self, text: str, top_k: int = 3) -> dict[str, Any]:
        probs = self.predict_proba(text)
        best_idx = int(np.argmax(probs))
        top_indices = np.argsort(probs)[::-1][:top_k]
        return {
            "predicted_group": ID_TO_LABEL[best_idx],
            "confidence": round(float(probs[best_idx]), 4),
            "confidence_pct": round(float(probs[best_idx] * 100), 1),
            "model_name": self.best_model_name,
            "top_predictions": [
                {"product_group": PRODUCT_GROUPS[int(i)], "probability": round(float(probs[int(i)]), 4)}
                for i in top_indices
            ],
        }


@lru_cache(maxsize=1)
def get_complaint_classifier() -> ComplaintClassifier:
    return ComplaintClassifier()
