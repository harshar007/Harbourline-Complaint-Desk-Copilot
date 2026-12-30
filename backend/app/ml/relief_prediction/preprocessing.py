"""Anti-leakage preprocessing and temporal split utilities for relief prediction."""

from __future__ import annotations

import pandas as pd

from backend.app.core.constants import (
    CONSTANT_DROP_COLUMNS,
    IDENTIFIER_COLUMNS,
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
    TEST_YEAR,
    TRAIN_YEARS,
)
from backend.app.core.exceptions import LeakageError

STRUCTURED_CATEGORICAL_COLS = (
    "product",
    "product_group",
    "sub_product",
    "issue",
    "sub_issue",
    "company",
    "state",
    "tags",
)

STRUCTURED_NUMERIC_COLS = (
    "month",
    "day_of_week",
    "narrative_words",
    "narrative_chars",
    "has_xxxx_mask",
)

NARRATIVE_COL = "narrative"

FORBIDDEN_FEATURE_COLS = frozenset(
    set(LEAKAGE_COLUMNS) | set(CONSTANT_DROP_COLUMNS) | set(IDENTIFIER_COLUMNS) | {TARGET_COLUMN}
)


def assert_no_leakage_columns(columns: list[str] | pd.Index) -> None:
    """Raise LeakageError if any forbidden/post-response column appears in features."""
    bad = sorted(FORBIDDEN_FEATURE_COLS.intersection(set(columns)))
    if bad:
        raise LeakageError(
            f"Forbidden leakage/target/ID column(s) detected in model features: {bad}"
        )


def prepare_relief_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct clean arrival-time-only features (no post-response leakage)."""
    frame = df.copy()

    for col in STRUCTURED_CATEGORICAL_COLS:
        if col not in frame.columns:
            frame[col] = "Unknown"
        frame[col] = frame[col].fillna("Unknown").astype(str)

    if "date_received" in frame.columns and ("month" not in frame.columns or "day_of_week" not in frame.columns):
        dt = pd.to_datetime(frame["date_received"], errors="coerce")
        frame["month"] = dt.dt.month.fillna(1).astype(int)
        frame["day_of_week"] = dt.dt.day_of_week.fillna(0).astype(int)

    narr = frame[NARRATIVE_COL].fillna("").astype(str) if NARRATIVE_COL in frame.columns else pd.Series("", index=frame.index)
    frame["narrative"] = narr
    frame["narrative_words"] = narr.str.split().str.len().astype(int)
    frame["narrative_chars"] = narr.str.len().astype(int)
    frame["has_xxxx_mask"] = narr.str.contains("XXXX", regex=False).astype(int)
    frame["month"] = pd.to_numeric(frame["month"], errors="coerce").fillna(1).astype(int)
    frame["day_of_week"] = pd.to_numeric(frame["day_of_week"], errors="coerce").fillna(0).astype(int)

    keep_cols = list(STRUCTURED_CATEGORICAL_COLS) + list(STRUCTURED_NUMERIC_COLS) + [NARRATIVE_COL]
    assert_no_leakage_columns(keep_cols)
    return frame[keep_cols]


def temporal_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strict chronological split: train on 2021–2022, test on 2023."""
    if "year" in df.columns:
        years = df["year"].astype(int)
    else:
        years = pd.to_datetime(df["date_received"]).dt.year.astype(int)

    train_df = df.loc[years.isin(TRAIN_YEARS)].copy().reset_index(drop=True)
    test_df = df.loc[years == TEST_YEAR].copy().reset_index(drop=True)
    if train_df.empty or test_df.empty:
        raise ValueError("Temporal split produced an empty train or test set.")
    return train_df, test_df
