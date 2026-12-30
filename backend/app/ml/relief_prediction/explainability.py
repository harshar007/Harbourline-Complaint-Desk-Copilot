"""SHAP explainability wrapper for individual relief predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from backend.app.ml.relief_prediction.feature_engineering import (
    get_readable_feature_name,
    to_dense_float32,
)


class ReliefExplainer:
    """Computes top SHAP feature contributions for a fitted sklearn relief pipeline."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline
        self.preprocessor = pipeline.named_steps["preprocessor"]
        self.model = pipeline.named_steps["model"]
        self.feature_names = list(self.preprocessor.get_feature_names_out())
        self._tree_explainer: shap.TreeExplainer | None = None
        if hasattr(self.model, "predict_proba") and type(self.model).__name__ in {
            "LGBMClassifier",
            "XGBClassifier",
        }:
            try:
                self._tree_explainer = shap.TreeExplainer(self.model)
            except Exception:
                self._tree_explainer = None

    def explain_one(self, feature_row: pd.DataFrame, top_k: int = 5) -> list[dict[str, Any]]:
        """Return top_k factors pushing relief probability up or down for a single complaint."""
        transformed = self.preprocessor.transform(feature_row)
        x_dense = to_dense_float32(transformed)
        shap_vals = self._compute_shap_values(x_dense)

        # Pair active/meaningful contributions (ignore zero-valued absent OHE columns with tiny noise)
        indices = np.argsort(np.abs(shap_vals))[::-1]
        reasons: list[dict[str, Any]] = []
        for idx in indices:
            val = float(shap_vals[idx])
            if abs(val) < 1e-4:
                continue
            raw_name = self.feature_names[idx]
            x_val = float(x_dense[0, idx])
            # For one-hot columns where value is 0, phrase clearly as absence or skip less-readable absences
            if raw_name.startswith("cat__") and x_val == 0.0:
                continue
            reasons.append(
                {
                    "feature": get_readable_feature_name(raw_name),
                    "impact": round(val, 4),
                    "direction": "increases relief likelihood" if val > 0 else "decreases relief likelihood",
                }
            )
            if len(reasons) >= top_k:
                break

        # Fallback if fewer than top_k active features matched
        if len(reasons) < top_k:
            seen = {r["feature"] for r in reasons}
            for idx in indices:
                readable = get_readable_feature_name(self.feature_names[idx])
                if readable in seen:
                    continue
                val = float(shap_vals[idx])
                reasons.append(
                    {
                        "feature": readable,
                        "impact": round(val, 4),
                        "direction": "increases relief likelihood" if val > 0 else "decreases relief likelihood",
                    }
                )
                if len(reasons) >= top_k:
                    break

        return reasons

    def _compute_shap_values(self, x_dense: np.ndarray) -> np.ndarray:
        if self._tree_explainer is not None:
            raw = self._tree_explainer.shap_values(x_dense)
            if isinstance(raw, list):
                return np.asarray(raw[1][0], dtype=float)
            arr = np.asarray(raw, dtype=float)
            if arr.ndim == 3:
                return arr[0, :, 1]
            return arr[0]

        # Linear fallback (e.g., LogisticRegression)
        if hasattr(self.model, "coef_"):
            coef = np.asarray(self.model.coef_[0], dtype=float)
            return x_dense[0] * coef

        return np.zeros(x_dense.shape[1], dtype=float)
