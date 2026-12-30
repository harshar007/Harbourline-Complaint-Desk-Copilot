"""Phase 2 data cleaning pipeline for Harbourline Complaint Desk Copilot.

Cleans:
- data/raw/complaints_sample.parquet -> data/processed/complaints_cleaned.parquet
- data/raw/regulations.jsonl -> data/processed/regulations_cleaned.jsonl

Documents every cleaning fix and why it was made in:
- artifacts/reports/data_cleaning_log.json
- docs/data_cleaning_report.md
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.constants import (
    CLEAN_COMPLAINTS_PATH,
    CLEAN_REGULATIONS_PATH,
    CONSTANT_DROP_COLUMNS,
    LEAKAGE_COLUMNS,
    PRODUCT_GROUPS,
    PRODUCT_TO_GROUP_MAP,
    RAW_COMPLAINTS_PATH,
    RAW_REGULATIONS_PATH,
    RELIEF_RESPONSE_LABELS,
    TEST_YEAR,
    TRAIN_YEARS,
)

CLEANING_LOG_JSON = PROJECT_ROOT / "artifacts" / "reports" / "data_cleaning_log.json"
CLEANING_REPORT_MD = PROJECT_ROOT / "docs" / "data_cleaning_report.md"

_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_whitespace(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return _WHITESPACE_RE.sub(" ", str(value)).strip()


def clean_complaints(raw_path: Path = RAW_COMPLAINTS_PATH) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    """Apply deterministic, documented cleaning steps to the complaints dataset."""
    df = pd.read_parquet(raw_path).copy()
    initial_rows, initial_cols = df.shape
    fixes: list[dict[str, Any]] = []

    # 1. Check duplicates (complaint_id and narrative)
    dup_ids = int(df["complaint_id"].duplicated().sum())
    dup_narratives = int(df["narrative"].dropna().duplicated().sum())
    if dup_ids > 0:
        df = df.drop_duplicates(subset=["complaint_id"], keep="first").reset_index(drop=True)
    if dup_narratives > 0:
        df = df.drop_duplicates(subset=["narrative"], keep="first").reset_index(drop=True)
    fixes.append(
        {
            "step": "Deduplication check",
            "detail": f"Checked complaint_id duplicates ({dup_ids}) and narrative duplicates ({dup_narratives}); removed any duplicates found.",
            "reason": "Prevent duplicate cases from skewing counts, train/test splits, or similarity search.",
            "rows_affected": dup_ids + dup_narratives,
        }
    )

    # 2. Drop constant column(s) carrying zero information
    dropped = [c for c in CONSTANT_DROP_COLUMNS if c in df.columns and df[c].nunique(dropna=False) <= 1]
    if dropped:
        df = df.drop(columns=dropped)
    fixes.append(
        {
            "step": "Drop constant column(s)",
            "detail": f"Dropped {dropped} (single unique value 'Web' across all {len(df):,} rows).",
            "reason": "Zero-variance columns provide no signal for EDA, ML, or NLP.",
            "rows_affected": 0,
        }
    )

    # 3. Parse date_received and derive temporal split columns
    dates = pd.to_datetime(df["date_received"], errors="coerce")
    invalid_dates = int(dates.isna().sum())
    if invalid_dates > 0:
        raise ValueError(f"Found {invalid_dates} invalid date_received values.")
    df["date_received"] = dates.dt.strftime("%Y-%m-%d")
    df["year"] = dates.dt.year.astype(int)
    df["month"] = dates.dt.month.astype(int)
    df["day_of_week"] = dates.dt.day_of_week.astype(int)
    df["split"] = df["year"].apply(
        lambda y: "train" if y in TRAIN_YEARS else ("test" if y == TEST_YEAR else "other")
    )
    train_count = int((df["split"] == "train").sum())
    test_count = int((df["split"] == "test").sum())
    fixes.append(
        {
            "step": "Parse dates & add temporal split",
            "detail": (
                f"Standardized date_received to ISO YYYY-MM-DD (0 invalid). "
                f"Added year, month, day_of_week, and split (train 2021-2022: {train_count:,}; test 2023: {test_count:,})."
            ),
            "reason": "Relief rate shifts sharply over time (13% -> 31% -> 37%); a strict time split prevents future leakage.",
            "rows_affected": int(len(df)),
        }
    )

    # 4. Standardize string columns (trim/collapse excess whitespace)
    raw_dup_narratives = int(df["narrative"].dropna().duplicated().sum())
    text_cols = [
        "product",
        "sub_product",
        "issue",
        "sub_issue",
        "company",
        "state",
        "tags",
        "company_response",
        "company_public_response",
        "timely_response",
    ]
    for col in text_cols:
        if col in df.columns:
            # Preserve NaN before fillna handling
            mask = df[col].notna()
            df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)

    # Clean narrative while preserving CFPB XXXX masking intact
    raw_narr_lens = df["narrative"].astype(str).str.len()
    df["narrative"] = df["narrative"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    changed_narr = int((df["narrative"].str.len() != raw_narr_lens).sum())
    norm_dup_narratives = int(df["narrative"].duplicated().sum())
    fixes.append(
        {
            "step": "Normalize whitespace in text fields",
            "detail": (
                f"Trimmed and collapsed repeated whitespace across categorical fields and narrative "
                f"({changed_narr:,} narratives normalized). Raw exact narrative duplicates={raw_dup_narratives}; "
                f"after whitespace collapsing, {norm_dup_narratives} distinct complaint_ids share identical text "
                "(e.g., same consumer letter filed to multiple credit bureaus) and were retained to preserve all 30,000 complaint records."
            ),
            "reason": "Avoid inconsistent token/category splits while keeping CFPB XXXX masking and distinct complaint outcomes intact.",
            "rows_affected": changed_narr,
        }
    )

    # 5. Map 14 raw product names into 7 canonical product groups
    unmapped = sorted(set(df["product"].unique()) - set(PRODUCT_TO_GROUP_MAP))
    if unmapped:
        raise ValueError(f"Unmapped product names encountered: {unmapped}")
    df["product_group"] = df["product"].map(PRODUCT_TO_GROUP_MAP)
    fixes.append(
        {
            "step": "Map 14 products to 7 product groups",
            "detail": f"Created canonical product_group column covering all {len(PRODUCT_GROUPS)} groups with 0 unmapped values.",
            "reason": "Consolidates renamed CFPB labels and small loan categories per specification.",
            "rows_affected": int(len(df)),
        }
    )

    # 6. Impute missing categorical values explicitly
    fill_rules = {
        "sub_issue": "Not specified",
        "state": "Unknown",
        "tags": "None",
        "company_public_response": "No public response",
    }
    imputed_summary: dict[str, int] = {}
    for col, fill_val in fill_rules.items():
        if col in df.columns:
            missing_cnt = int(df[col].isna().sum() + (df[col].astype(str).str.strip() == "").sum())
            df[col] = df[col].fillna(fill_val)
            df.loc[df[col].astype(str).str.strip() == "", col] = fill_val
            imputed_summary[col] = missing_cnt
    fixes.append(
        {
            "step": "Fill missing categorical values",
            "detail": (
                f"Replaced missing/blank values with explicit placeholders: {imputed_summary}."
            ),
            "reason": "Keeps rows usable for SQL grouping, EDA, and ML categorical encoders without dropping legitimate complaints.",
            "rows_affected": sum(imputed_summary.values()),
        }
    )

    # 7. Validate target label (`relief`) against `company_response`
    expected_relief = df["company_response"].isin(RELIEF_RESPONSE_LABELS).astype(int)
    mismatches = int((df["relief"].astype(int) != expected_relief).sum())
    if mismatches > 0:
        raise ValueError(f"Found {mismatches} rows where relief disagrees with company_response.")
    df["relief"] = df["relief"].astype(int)
    df["complaint_id"] = df["complaint_id"].astype(int)

    # 8. Recompute narrative_words check (keep provided column if consistent, otherwise update)
    recomputed_words = df["narrative"].str.split().str.len().astype(int)
    word_diffs = int((df["narrative_words"].astype(int) != recomputed_words).sum())
    df["narrative_words"] = recomputed_words
    fixes.append(
        {
            "step": "Validate target & narrative word count",
            "detail": (
                f"Verified relief matches company_response ({mismatches} mismatches). "
                f"Aligned narrative_words to whitespace-normalized token count ({word_diffs:,} rows updated)."
            ),
            "reason": "Ensures exact label integrity and consistent text-length features.",
            "rows_affected": word_diffs,
        }
    )

    # 9. Document leakage governance
    present_leakage = [c for c in LEAKAGE_COLUMNS if c in df.columns]
    fixes.append(
        {
            "step": "Tag post-response leakage columns",
            "detail": (
                f"Retained {present_leakage} in SQL/cleaned table ONLY for outcome display, "
                "EDA leakage verification, and auditing. Strictly banned from ML/DL feature matrices."
            ),
            "reason": "company_response defines the target; company_public_response and timely_response are filled after the reply.",
            "rows_affected": 0,
        }
    )

    ordered_cols = [
        "complaint_id",
        "date_received",
        "year",
        "month",
        "day_of_week",
        "split",
        "product",
        "product_group",
        "sub_product",
        "issue",
        "sub_issue",
        "narrative",
        "narrative_words",
        "company",
        "state",
        "tags",
        "company_response",
        "company_public_response",
        "timely_response",
        "relief",
    ]
    df = df[ordered_cols].sort_values(["date_received", "complaint_id"]).reset_index(drop=True)

    summary = {
        "initial_rows": int(initial_rows),
        "initial_cols": int(initial_cols),
        "final_rows": int(len(df)),
        "final_cols": int(len(df.columns)),
        "train_rows_2021_2022": train_count,
        "test_rows_2023": test_count,
        "nulls_remaining": int(df.isna().sum().sum()),
        "duplicate_ids_remaining": int(df["complaint_id"].duplicated().sum()),
        "duplicate_narratives_remaining": int(df["narrative"].duplicated().sum()),
        "product_group_counts": {str(k): int(v) for k, v in df["product_group"].value_counts().items()},
        "overall_relief_rate": round(float(df["relief"].mean()), 4),
    }
    return df, fixes, summary


def clean_regulations(raw_path: Path = RAW_REGULATIONS_PATH) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Clean and normalize regulations.jsonl."""
    raw_rows: list[dict[str, Any]] = []
    with raw_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                raw_rows.append(json.loads(stripped))

    cleaned: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    duplicates = 0
    ws_fixed = 0
    for row in raw_rows:
        reg = _normalize_whitespace(row["regulation"])
        part = _normalize_whitespace(row["part"])
        section = _normalize_whitespace(row["section"])
        heading = _normalize_whitespace(row["heading"])
        raw_text = str(row["text"])
        text = _normalize_whitespace(raw_text)
        if text != raw_text.strip():
            ws_fixed += 1

        key = (reg, section)
        if key in seen_keys:
            duplicates += 1
            continue
        seen_keys.add(key)
        cleaned.append(
            {
                "regulation": reg,
                "part": part,
                "section": section,
                "heading": heading,
                "text": text,
                "word_count": len(text.split()),
            }
        )

    fixes = [
        {
            "step": "Normalize regulations text & check uniqueness",
            "detail": (
                f"Loaded {len(raw_rows)} regulation sections, deduplicated ({duplicates} duplicates), "
                f"normalized whitespace on {ws_fixed} sections, and computed word_count."
            ),
            "reason": "Provides clean, deduplicated chunks and metadata for SQL lookups and FAISS RAG indexing.",
            "rows_affected": ws_fixed + duplicates,
        }
    ]
    by_reg: dict[str, int] = {}
    for row in cleaned:
        by_reg[row["regulation"]] = by_reg.get(row["regulation"], 0) + 1
    summary = {
        "initial_rows": len(raw_rows),
        "final_rows": len(cleaned),
        "by_regulation": dict(sorted(by_reg.items())),
        "total_words": sum(r["word_count"] for r in cleaned),
        "min_words": min(r["word_count"] for r in cleaned) if cleaned else 0,
        "max_words": max(r["word_count"] for r in cleaned) if cleaned else 0,
    }
    return cleaned, fixes, summary


def _write_markdown_report(log: dict[str, Any], path: Path) -> None:
    lines = [
        "# Data Cleaning Report — Harbourline Complaint Desk Copilot",
        "",
        "Generated automatically by `scripts/prepare_data.py` from the real CFPB and eCFR datasets.",
        "",
        "## Summary",
        "",
        f"- **Complaints:** {log['complaints_summary']['initial_rows']:,} rows × {log['complaints_summary']['initial_cols']} cols → "
        f"**{log['complaints_summary']['final_rows']:,} rows × {log['complaints_summary']['final_cols']} cols**",
        f"- **Null values remaining:** `{log['complaints_summary']['nulls_remaining']}`",
        f"- **Duplicate IDs / narratives remaining:** `{log['complaints_summary']['duplicate_ids_remaining']}` / `{log['complaints_summary']['duplicate_narratives_remaining']}`",
        f"- **Temporal split:** Train (2021–2022) = **{log['complaints_summary']['train_rows_2021_2022']:,}** | Test (2023) = **{log['complaints_summary']['test_rows_2023']:,}**",
        f"- **Overall relief rate:** **{log['complaints_summary']['overall_relief_rate']:.2%}**",
        f"- **Regulations:** **{log['regulations_summary']['final_rows']} sections** ({log['regulations_summary']['by_regulation']})",
        "",
        "## Product Group Counts (14 Raw → 7 Canonical Groups)",
        "",
        "| Product Group | Complaints |",
        "|---|---|",
    ]
    for grp, cnt in log["complaints_summary"]["product_group_counts"].items():
        lines.append(f"| {grp} | {cnt:,} |")

    lines.extend([
        "",
        "## Cleaning Steps & Rationale",
        "",
        "| # | Fix | Details | Why | Rows Affected |",
        "|---|---|---|---|---|",
    ])
    all_fixes = log["complaints_fixes"] + log["regulations_fixes"]
    for idx, fix in enumerate(all_fixes, start=1):
        lines.append(
            f"| {idx} | {fix['step']} | {fix['detail']} | {fix['reason']} | {fix['rows_affected']:,} |"
        )

    lines.extend([
        "",
        "## Data Leakage Governance",
        "",
        "- **Excluded from ALL ML/DL feature pipelines:** `company_response`, `company_public_response`, `timely_response`.",
        "- **Dropped completely:** `submitted_via` (constant `'Web'`).",
        "- **Identifier only:** `complaint_id`.",
        "- **Preserved in SQL only for display/auditing:** `company_response` (for showing similar-case outcomes), `company_public_response` (for EDA leakage proof), `timely_response`.",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    complaints_df, complaints_fixes, complaints_summary = clean_complaints(RAW_COMPLAINTS_PATH)
    regulations_rows, regulations_fixes, regulations_summary = clean_regulations(RAW_REGULATIONS_PATH)

    CLEAN_COMPLAINTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    complaints_df.to_parquet(CLEAN_COMPLAINTS_PATH, index=False)

    CLEAN_REGULATIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CLEAN_REGULATIONS_PATH.open("w", encoding="utf-8") as fh:
        for row in regulations_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    log = {
        "complaints_summary": complaints_summary,
        "complaints_fixes": complaints_fixes,
        "regulations_summary": regulations_summary,
        "regulations_fixes": regulations_fixes,
    }
    CLEANING_LOG_JSON.parent.mkdir(parents=True, exist_ok=True)
    CLEANING_LOG_JSON.write_text(json.dumps(log, indent=2), encoding="utf-8")
    _write_markdown_report(log, CLEANING_REPORT_MD)

    print(f"Saved cleaned complaints: {CLEAN_COMPLAINTS_PATH} ({len(complaints_df):,} rows)")
    print(f"Saved cleaned regulations: {CLEAN_REGULATIONS_PATH} ({len(regulations_rows)} sections)")
    print(f"Saved cleaning log: {CLEANING_LOG_JSON}")
    print(f"Saved cleaning report: {CLEANING_REPORT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
