"""Feature transformers for structured + narrative TF-IDF relief modeling."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.app.ml.relief_prediction.preprocessing import (
    NARRATIVE_COL,
    STRUCTURED_CATEGORICAL_COLS,
    STRUCTURED_NUMERIC_COLS,
)


def build_structured_preprocessor(*, scale_numeric: bool = False) -> ColumnTransformer:
    """One-hot encode arrival-time categorical fields and pass/scale numeric fields."""
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=10),
                list(STRUCTURED_CATEGORICAL_COLS),
            ),
            ("num", num_transformer, list(STRUCTURED_NUMERIC_COLS)),
        ],
        remainder="drop",
    )


def build_combined_preprocessor(
    *,
    tfidf_max_features: int = 8000,
    svd_components: int = 64,
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Combine structured OHE + numeric features with dense TF-IDF+SVD narrative features."""
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    text_pipe = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=tfidf_max_features,
                    ngram_range=(1, 2),
                    min_df=5,
                    sublinear_tf=True,
                    stop_words="english",
                ),
            ),
            ("svd", TruncatedSVD(n_components=svd_components, random_state=42)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=10),
                list(STRUCTURED_CATEGORICAL_COLS),
            ),
            ("num", num_transformer, list(STRUCTURED_NUMERIC_COLS)),
            ("text", text_pipe, NARRATIVE_COL),
        ],
        remainder="drop",
    )


def to_dense_float32(matrix) -> np.ndarray:
    """Convert sparse/dense matrix to contiguous float32 ndarray (for SHAP/trees)."""
    if sparse.issparse(matrix):
        return matrix.toarray().astype(np.float32)
    return np.asarray(matrix, dtype=np.float32)


def get_readable_feature_name(raw_name: str) -> str:
    """Convert sklearn ColumnTransformer feature names into human-readable labels."""
    if raw_name.startswith("cat__"):
        body = raw_name.removeprefix("cat__")
        for col in STRUCTURED_CATEGORICAL_COLS:
            prefix = f"{col}_"
            if body.startswith(prefix):
                val = body.removeprefix(prefix)
                return f"{col.replace('_', ' ')} = {val}"
        return body.replace("_", " ")
    if raw_name.startswith("num__"):
        return raw_name.removeprefix("num__").replace("_", " ")
    if raw_name.startswith("text__"):
        return f"narrative topic {raw_name.removeprefix('text__').replace('truncatedsvd', 'SVD_')}"
    return raw_name
