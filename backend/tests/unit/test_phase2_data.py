"""Unit and integration tests for Phase 2 data cleaning, SQL loading, and EDA."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from backend.app.core.constants import (
    CLEAN_COMPLAINTS_PATH,
    CLEAN_REGULATIONS_PATH,
    DEFAULT_SQLITE_PATH,
    EXPECTED_COMPLAINTS_ROWS,
    EXPECTED_REGULATION_COUNTS,
    EXPECTED_REGULATIONS_ROWS,
    PRODUCT_GROUPS,
    PROJECT_ROOT,
)
from backend.app.database.connection import create_db_engine, get_db_session
from backend.app.database.repositories.complaint_repository import ComplaintRepository
from backend.app.database.repositories.regulation_repository import RegulationRepository


class TestPhase2CleanedData(unittest.TestCase):
    def test_cleaned_complaints_contract(self) -> None:
        self.assertTrue(CLEAN_COMPLAINTS_PATH.is_file())
        df = pd.read_parquet(CLEAN_COMPLAINTS_PATH)
        self.assertEqual(len(df), EXPECTED_COMPLAINTS_ROWS)
        self.assertNotIn("submitted_via", df.columns)
        self.assertEqual(int(df.isna().sum().sum()), 0)
        self.assertEqual(int(df["complaint_id"].duplicated().sum()), 0)
        # Raw parquet has 0 exact duplicate narratives; after whitespace normalization,
        # 194 distinct complaint_ids share identical text (e.g., same letter to multiple bureaus).
        raw_df = pd.read_parquet(PROJECT_ROOT / "data" / "raw" / "complaints_sample.parquet")
        self.assertEqual(int(raw_df["narrative"].duplicated().sum()), 0)
        self.assertEqual(int(df["narrative"].duplicated().sum()), 194)
        self.assertEqual(set(df["product_group"].unique()), set(PRODUCT_GROUPS))
        self.assertEqual(int((df["split"] == "train").sum()), 16508)
        self.assertEqual(int((df["split"] == "test").sum()), 13492)
        self.assertEqual(set(df.loc[df["split"] == "train", "year"].unique()), {2021, 2022})
        self.assertEqual(set(df.loc[df["split"] == "test", "year"].unique()), {2023})

    def test_cleaned_regulations_contract(self) -> None:
        self.assertTrue(CLEAN_REGULATIONS_PATH.is_file())
        rows = [
            json.loads(line)
            for line in CLEAN_REGULATIONS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(rows), EXPECTED_REGULATIONS_ROWS)
        counts: dict[str, int] = {}
        for row in rows:
            counts[row["regulation"]] = counts.get(row["regulation"], 0) + 1
            self.assertGreater(row["word_count"], 0)
        self.assertEqual(counts, EXPECTED_REGULATION_COUNTS)


class TestPhase2Database(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(DEFAULT_SQLITE_PATH.is_file())
        self.engine = create_db_engine(f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}")

    def tearDown(self) -> None:
        self.engine.dispose()

    def test_row_counts_and_repositories(self) -> None:
        with get_db_session(self.engine) as session:
            c_repo = ComplaintRepository(session)
            r_repo = RegulationRepository(session)

            self.assertEqual(c_repo.count(), EXPECTED_COMPLAINTS_ROWS)
            self.assertEqual(r_repo.count(), EXPECTED_REGULATIONS_ROWS)
            self.assertEqual(r_repo.counts_by_regulation(), EXPECTED_REGULATION_COUNTS)

            sample = c_repo.get_by_id(6953891)
            self.assertIsNotNone(sample)
            self.assertEqual(sample.product_group, "Bank account")

            reg = r_repo.get_section("Regulation E", "§1005.11")
            self.assertIsNotNone(reg)

            stats = c_repo.overview_stats()
            self.assertEqual(stats["total_complaints"], EXPECTED_COMPLAINTS_ROWS)
            self.assertEqual(len(stats["by_year"]), 3)
            self.assertEqual(len(stats["by_product_group"]), 7)

    def test_pdf_sample_debt_collection_2023_query(self) -> None:
        with self.engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT COUNT(*) AS cnt, ROUND(AVG(relief), 3) AS relief_rate "
                    "FROM complaints WHERE year = 2023 AND product_group = 'Debt collection'"
                )
            ).one()
            self.assertGreater(row[0], 0)
            self.assertGreaterEqual(row[1], 0.0)
            self.assertLessEqual(row[1], 1.0)


class TestPhase2EDAArtifacts(unittest.TestCase):
    def test_charts_and_reports_exist(self) -> None:
        eda_json = PROJECT_ROOT / "artifacts" / "reports" / "eda_summary.json"
        self.assertTrue(eda_json.is_file())
        data = json.loads(eda_json.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(data["findings"]), 5)
        for rel_chart in data["charts"]:
            chart_path = Path(PROJECT_ROOT) / rel_chart
            with self.subTest(chart=rel_chart):
                self.assertTrue(chart_path.is_file())
                self.assertGreater(chart_path.stat().st_size, 10_000)
        self.assertTrue((PROJECT_ROOT / "docs" / "data_cleaning_report.md").is_file())
        self.assertTrue((PROJECT_ROOT / "docs" / "eda_findings.md").is_file())


if __name__ == "__main__":
    unittest.main()
