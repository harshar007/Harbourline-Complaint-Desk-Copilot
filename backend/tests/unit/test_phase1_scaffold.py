"""Unit tests for Phase 1 project scaffold, constants, and dataset inspector."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from backend.app.core.constants import (
    ALLOWED_RELIEF_FEATURE_COLUMNS,
    CONSTANT_DROP_COLUMNS,
    EXPECTED_COMPLAINTS_COLS,
    EXPECTED_COMPLAINTS_COLUMNS,
    EXPECTED_COMPLAINTS_ROWS,
    EXPECTED_REGULATION_COUNTS,
    EXPECTED_REGULATIONS_ROWS,
    LEAKAGE_COLUMNS,
    PRODUCT_GROUPS,
    PRODUCT_TO_GROUP_MAP,
    PROJECT_ROOT,
    TARGET_COLUMN,
    TEST_YEAR,
    TRAIN_YEARS,
    get_risk_band,
    map_product_group,
)
from scripts.inspect_datasets import inspect_regulations, main as inspect_main


class TestPhase1Scaffold(unittest.TestCase):
    def test_expected_directories_exist(self) -> None:
        required_dirs = [
            "backend/app/api/routes",
            "backend/app/api/schemas",
            "backend/app/core",
            "backend/app/database/repositories",
            "backend/app/database/migrations",
            "backend/app/services",
            "backend/app/ml/relief_prediction",
            "backend/app/ml/complaint_classification",
            "backend/app/rag/regulations",
            "backend/app/rag/similar_cases",
            "backend/app/agent/tools",
            "backend/app/guardrails",
            "backend/app/monitoring",
            "backend/tests/unit",
            "backend/tests/integration",
            "backend/tests/safety",
            "backend/tests/rag",
            "frontend/src/components",
            "frontend/src/pages",
            "frontend/src/services",
            "data/raw",
            "data/processed",
            "data/databases",
            "data/vector_stores/regulations",
            "data/vector_stores/similar_cases",
            "notebooks",
            "artifacts/models/relief_prediction",
            "artifacts/models/complaint_classifier",
            "artifacts/reports",
            "artifacts/charts",
            "artifacts/evaluation",
            "mlruns",
            "docs",
            "scripts",
        ]
        for rel in required_dirs:
            with self.subTest(directory=rel):
                self.assertTrue((PROJECT_ROOT / rel).is_dir(), f"Missing directory: {rel}")

    def test_expected_phase1_files_exist(self) -> None:
        required_files = [
            ".gitignore",
            ".env.example",
            "requirements.txt",
            "backend/requirements.txt",
            "README.md",
            "docs/architecture.md",
            "docs/data_dictionary.md",
            "backend/app/core/constants.py",
            "scripts/inspect_datasets.py",
        ]
        for rel in required_files:
            with self.subTest(file=rel):
                self.assertTrue((PROJECT_ROOT / rel).is_file(), f"Missing file: {rel}")


class TestConstantsAndGovernance(unittest.TestCase):
    def test_product_mapping_covers_14_names_and_7_groups(self) -> None:
        self.assertEqual(len(PRODUCT_TO_GROUP_MAP), 14)
        self.assertEqual(len(PRODUCT_GROUPS), 7)
        self.assertEqual(set(PRODUCT_TO_GROUP_MAP.values()), set(PRODUCT_GROUPS))
        self.assertEqual(map_product_group("Checking or savings account"), "Bank account")
        with self.assertRaises(ValueError):
            map_product_group("Unknown Banking Product")

    def test_no_leakage_or_target_or_constant_in_allowed_features(self) -> None:
        forbidden = set(LEAKAGE_COLUMNS) | set(CONSTANT_DROP_COLUMNS) | {TARGET_COLUMN}
        overlap = forbidden.intersection(ALLOWED_RELIEF_FEATURE_COLUMNS)
        self.assertEqual(overlap, set())

    def test_expected_dataset_contracts(self) -> None:
        self.assertEqual(EXPECTED_COMPLAINTS_ROWS, 30_000)
        self.assertEqual(EXPECTED_COMPLAINTS_COLS, 16)
        self.assertEqual(len(EXPECTED_COMPLAINTS_COLUMNS), 16)
        self.assertEqual(EXPECTED_REGULATIONS_ROWS, 136)
        self.assertEqual(sum(EXPECTED_REGULATION_COUNTS.values()), 136)
        self.assertEqual(TRAIN_YEARS, (2021, 2022))
        self.assertEqual(TEST_YEAR, 2023)

    def test_risk_bands(self) -> None:
        self.assertEqual(get_risk_band(0.0), "Low")
        self.assertEqual(get_risk_band(0.249), "Low")
        self.assertEqual(get_risk_band(0.25), "Medium")
        self.assertEqual(get_risk_band(0.499), "Medium")
        self.assertEqual(get_risk_band(0.50), "High")
        self.assertEqual(get_risk_band(1.0), "High")
        with self.assertRaises(ValueError):
            get_risk_band(1.5)


class TestInspectDatasetsScript(unittest.TestCase):
    def test_missing_datasets_return_exit_code_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code = inspect_main(
                [
                    "--complaints",
                    str(Path(tmp) / "missing.parquet"),
                    "--regulations",
                    str(Path(tmp) / "missing.jsonl"),
                ]
            )
            self.assertEqual(code, 2)

    def test_inspect_regulations_detects_schema_and_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg_file = Path(tmp) / "sample_regs.jsonl"
            records = [
                {
                    "regulation": "Regulation E",
                    "part": "Part 1005",
                    "section": "§1005.11",
                    "heading": "Procedures for resolving errors.",
                    "text": "The term error means an unauthorized electronic fund transfer.",
                }
            ]
            reg_file.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
            result = inspect_regulations(reg_file)
            self.assertEqual(result["rows"], 1)
            self.assertEqual(result["missing_columns"], [])
            self.assertEqual(result["duplicate_sections"], 0)
            self.assertFalse(result["checks"]["row_count_matches"])
            self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
