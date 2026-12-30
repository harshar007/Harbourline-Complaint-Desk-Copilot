"""Preprocessing and label encoding for 7-group complaint classification."""

from __future__ import annotations

import pandas as pd

from backend.app.core.constants import PRODUCT_GROUPS, TEST_YEAR, TRAIN_YEARS

LABEL_TO_ID = {label: idx for idx, label in enumerate(PRODUCT_GROUPS)}
ID_TO_LABEL = {idx: label for idx, label in enumerate(PRODUCT_GROUPS)}


def truncate_words(text: str, max_words: int = 256) -> str:
    """Truncate long complaint narratives cleanly for deep learning models."""
    words = str(text or "").split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


def load_classification_splits(
    complaints_path: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load cleaned complaints and return strict chronological 2021-2022 vs 2023 splits."""
    df = pd.read_parquet(complaints_path)
    df = df[["complaint_id", "year", "narrative", "product_group"]].copy()
    df["narrative"] = df["narrative"].fillna("").astype(str)
    df["label_id"] = df["product_group"].map(LABEL_TO_ID).astype(int)

    train_df = df.loc[df["year"].isin(TRAIN_YEARS)].reset_index(drop=True)
    test_df = df.loc[df["year"] == TEST_YEAR].reset_index(drop=True)
    return train_df, test_df
