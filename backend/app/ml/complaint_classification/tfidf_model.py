"""TF-IDF + Logistic Regression baseline classifier for complaint product groups."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_tfidf_classifier() -> Pipeline:
    """Build balanced TF-IDF (word 1-2 grams) + Logistic Regression pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=35_000,
                    ngram_range=(1, 2),
                    min_df=3,
                    sublinear_tf=True,
                    stop_words="english",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=2.5,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def predict_proba_tfidf(pipeline: Pipeline, texts: list[str]) -> np.ndarray:
    return np.asarray(pipeline.predict_proba(texts), dtype=float)
