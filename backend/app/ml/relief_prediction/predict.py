"""Runtime inference service for the relief prediction model + SHAP explainer."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from backend.app.core.constants import ARTIFACTS_DIR, get_risk_band
from backend.app.core.exceptions import ArtifactMissingError
from backend.app.ml.relief_prediction.explainability import ReliefExplainer
from backend.app.ml.relief_prediction.preprocessing import prepare_relief_features

DEFAULT_MODEL_DIR = ARTIFACTS_DIR / "models" / "relief_prediction"


class ReliefPredictor:
    """Loads the trained relief model and serves probability + risk band + SHAP reasons."""

    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR) -> None:
        model_path = model_dir / "best_relief_model.joblib"
        meta_path = model_dir / "metadata.json"
        if not model_path.exists():
            raise ArtifactMissingError(
                f"Relief model not found at {model_path}. Run training first."
            )
        self.pipeline = joblib.load(model_path)
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.explainer = ReliefExplainer(self.pipeline)

    def predict_record(self, complaint: dict[str, Any], top_k_reasons: int = 5) -> dict[str, Any]:
        """Predict relief probability for a single complaint dict (arrival-time fields only)."""
        row_df = prepare_relief_features(pd.DataFrame([complaint]))
        prob = float(self.pipeline.predict_proba(row_df)[0, 1])
        risk_band = get_risk_band(prob)
        reasons = self.explainer.explain_one(row_df, top_k=top_k_reasons)
        return {
            "complaint_id": complaint.get("complaint_id"),
            "relief_probability": round(prob, 4),
            "relief_probability_pct": round(prob * 100, 1),
            "risk_band": risk_band,
            "model_name": self.metadata.get("best_model", "unknown"),
            "top_reasons": reasons,
            "uncertainty_note": (
                "Probabilistic estimate based on 2021–2022 historical complaints (2023 test ROC-AUC: "
                f"{self.metadata.get('models', {}).get(self.metadata.get('best_model', ''), {}).get('test_default_05', {}).get('roc_auc', 'N/A')}). "
                "This is a triage aid—not a decision or refund guarantee."
            ),
        }


@lru_cache(maxsize=1)
def get_relief_predictor() -> ReliefPredictor:
    return ReliefPredictor()
