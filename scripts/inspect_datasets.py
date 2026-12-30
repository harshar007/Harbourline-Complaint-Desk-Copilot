"""Phase 1 dataset inspection script for Harbourline Complaint Desk Copilot.

Inspects the real supplied datasets without generating any synthetic data:
- data/raw/complaints_sample.parquet (expected: 30,000 rows, 16 columns)
- data/raw/regulations.jsonl (expected: 136 sections across Reg E, Z, F, V)

Exit codes:
- 0: Both datasets present and passed structural validation.
- 1: Dataset(s) present, but failed validation or unreadable.
- 2: One or both raw dataset files are missing from disk.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.constants import (
    CONSTANT_DROP_COLUMNS,
    DATASET_DOWNLOAD_URL,
    EXPECTED_COMPLAINTS_COLS,
    EXPECTED_COMPLAINTS_COLUMNS,
    EXPECTED_COMPLAINTS_ROWS,
    EXPECTED_REGULATION_COUNTS,
    EXPECTED_REGULATIONS_COLUMNS,
    EXPECTED_REGULATIONS_ROWS,
    LEAKAGE_COLUMNS,
    PRODUCT_TO_GROUP_MAP,
    RAW_COMPLAINTS_PATH,
    RAW_REGULATIONS_PATH,
)


def inspect_regulations(path: Path) -> dict[str, Any]:
    """Validate and summarize regulations.jsonl using only the standard library."""
    rows: list[dict[str, Any]] = []
    malformed_lines = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError:
                malformed_lines += 1

    keys_union: set[str] = set()
    for row in rows:
        keys_union.update(row.keys())

    missing_cols = [c for c in EXPECTED_REGULATIONS_COLUMNS if c not in keys_union]
    extra_cols = sorted(keys_union - set(EXPECTED_REGULATIONS_COLUMNS))
    reg_counts = dict(sorted(Counter(r.get("regulation") for r in rows).items()))
    section_ids = [(r.get("regulation"), r.get("section")) for r in rows]
    duplicate_sections = len(section_ids) - len(set(section_ids))
    missing_text = sum(1 for r in rows if not str(r.get("text") or "").strip())
    word_counts = [len(str(r.get("text") or "").split()) for r in rows]

    checks = {
        "row_count_matches": len(rows) == EXPECTED_REGULATIONS_ROWS,
        "no_malformed_lines": malformed_lines == 0,
        "no_missing_columns": len(missing_cols) == 0,
        "regulation_counts_match": reg_counts == dict(sorted(EXPECTED_REGULATION_COUNTS.items())),
        "no_duplicate_sections": duplicate_sections == 0,
        "no_empty_texts": missing_text == 0,
    }

    return {
        "path": str(path),
        "rows": len(rows),
        "expected_rows": EXPECTED_REGULATIONS_ROWS,
        "columns": sorted(keys_union),
        "missing_columns": missing_cols,
        "extra_columns": extra_cols,
        "malformed_lines": malformed_lines,
        "regulation_counts": reg_counts,
        "expected_regulation_counts": EXPECTED_REGULATION_COUNTS,
        "duplicate_sections": duplicate_sections,
        "empty_texts": missing_text,
        "word_count_min": min(word_counts) if word_counts else 0,
        "word_count_max": max(word_counts) if word_counts else 0,
        "checks": checks,
        "passed": all(checks.values()),
    }


def inspect_complaints(path: Path) -> dict[str, Any]:
    """Validate and summarize complaints_sample.parquet using pandas/pyarrow."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError(
            "pandas and pyarrow are required to inspect complaints_sample.parquet. "
            "Install them with: uv pip install pandas pyarrow"
        ) from exc

    df = pd.read_parquet(path)
    cols = list(df.columns)
    missing_cols = [c for c in EXPECTED_COMPLAINTS_COLUMNS if c not in cols]
    extra_cols = [c for c in cols if c not in EXPECTED_COMPLAINTS_COLUMNS]
    null_counts = {col: int(cnt) for col, cnt in df.isna().sum().items()}

    duplicate_ids = int(df["complaint_id"].duplicated().sum()) if "complaint_id" in df else -1
    duplicate_narratives = (
        int(df["narrative"].dropna().duplicated().sum()) if "narrative" in df else -1
    )

    year_summary: dict[str, dict[str, Any]] = {}
    date_min = None
    date_max = None
    if "date_received" in df:
        dates = pd.to_datetime(df["date_received"], errors="coerce")
        date_min = str(dates.min().date()) if dates.notna().any() else None
        date_max = str(dates.max().date()) if dates.notna().any() else None
        years = dates.dt.year
        for year in sorted(years.dropna().unique()):
            mask = years == year
            entry: dict[str, Any] = {"complaints": int(mask.sum())}
            if "relief" in df:
                entry["relief_rate"] = round(float(df.loc[mask, "relief"].mean()), 4)
            year_summary[str(int(year))] = entry

    raw_products: list[str] = []
    unmapped_products: list[str] = []
    mapped_group_counts: dict[str, int] = {}
    if "product" in df:
        raw_products = sorted(df["product"].dropna().astype(str).unique().tolist())
        unmapped_products = [p for p in raw_products if p not in PRODUCT_TO_GROUP_MAP]
        mapped = df["product"].map(PRODUCT_TO_GROUP_MAP)
        mapped_group_counts = {str(k): int(v) for k, v in mapped.value_counts(dropna=False).items()}

    constant_cols = {}
    for col in CONSTANT_DROP_COLUMNS:
        if col in df:
            unique_vals = df[col].dropna().unique().tolist()
            constant_cols[col] = {
                "unique_count": len(unique_vals),
                "sample_values": [str(v) for v in unique_vals[:5]],
            }

    narrative_stats: dict[str, Any] = {}
    if "narrative_words" in df:
        s = df["narrative_words"].dropna()
        narrative_stats = {
            "min": int(s.min()),
            "median": float(s.median()),
            "p95": float(s.quantile(0.95)),
            "max": int(s.max()),
        }

    overall_relief_rate = round(float(df["relief"].mean()), 4) if "relief" in df else None
    leakage_present = [col for col in LEAKAGE_COLUMNS if col in cols]

    checks = {
        "row_count_matches": len(df) == EXPECTED_COMPLAINTS_ROWS,
        "col_count_matches": len(cols) == EXPECTED_COMPLAINTS_COLS,
        "no_missing_columns": len(missing_cols) == 0,
        "no_duplicate_ids": duplicate_ids == 0,
        "all_products_mapped": len(unmapped_products) == 0,
    }

    return {
        "path": str(path),
        "rows": int(len(df)),
        "expected_rows": EXPECTED_COMPLAINTS_ROWS,
        "columns_count": len(cols),
        "expected_columns_count": EXPECTED_COMPLAINTS_COLS,
        "columns": cols,
        "missing_columns": missing_cols,
        "extra_columns": extra_cols,
        "null_counts": null_counts,
        "duplicate_complaint_ids": duplicate_ids,
        "duplicate_narratives": duplicate_narratives,
        "date_range": {"min": date_min, "max": date_max},
        "overall_relief_rate": overall_relief_rate,
        "by_year": year_summary,
        "unique_products_count": len(raw_products),
        "unmapped_products": unmapped_products,
        "product_group_counts": mapped_group_counts,
        "constant_columns_to_drop": constant_cols,
        "leakage_columns_present_excluded_from_model": leakage_present,
        "narrative_words_stats": narrative_stats,
        "checks": checks,
        "passed": all(checks.values()),
    }


def _print_missing_instructions(missing: list[Path]) -> None:
    print("ERROR: Required raw dataset file(s) not found:")
    for path in missing:
        print(f"  - {path}")
    print("\nNo synthetic data will be generated.")
    print(f"Download the official dataset archive from the HCL-GUVI PDF link:\n  {DATASET_DOWNLOAD_URL}")
    print("Extract both files into data/raw/ and re-run:")
    print("  python scripts/inspect_datasets.py")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect Harbourline raw datasets.")
    parser.add_argument("--complaints", type=Path, default=RAW_COMPLAINTS_PATH)
    parser.add_argument("--regulations", type=Path, default=RAW_REGULATIONS_PATH)
    parser.add_argument("--report-out", type=Path, default=None)
    args = parser.parse_args(argv)

    missing = [p for p in (args.complaints, args.regulations) if not p.exists()]
    if missing:
        _print_missing_instructions(missing)
        return 2

    report: dict[str, Any] = {}
    try:
        report["regulations"] = inspect_regulations(args.regulations)
        report["complaints"] = inspect_complaints(args.complaints)
    except Exception as exc:
        print(f"ERROR during dataset inspection: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report, indent=2))

    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved inspection report to {args.report_out}")

    all_passed = bool(report["regulations"]["passed"] and report["complaints"]["passed"])
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
