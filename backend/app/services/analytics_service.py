"""Analytics, drift, fairness, and model metrics aggregation service."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from backend.app.core.constants import ARTIFACTS_DIR, CLEAN_COMPLAINTS_PATH
from backend.app.database.connection import get_db_session
from backend.app.database.repositories.complaint_repository import ComplaintRepository
from backend.app.database.repositories.regulation_repository import RegulationRepository
from backend.app.monitoring.drift_detection import compute_drift_report
from backend.app.monitoring.fairness import load_fairness_audit
from backend.app.monitoring.latency import latency_monitor


def _read_json_if_exists(path) -> dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def get_analytics_overview() -> dict[str, Any]:
    with get_db_session() as session:
        stats = ComplaintRepository(session).overview_stats()
        reg_counts = RegulationRepository(session).counts_by_regulation()
        reg_total = sum(reg_counts.values())

    eda = _read_json_if_exists(ARTIFACTS_DIR / "reports" / "eda_summary.json") or {}
    drift: dict[str, Any] = {}
    if CLEAN_COMPLAINTS_PATH.exists():
        df = pd.read_parquet(CLEAN_COMPLAINTS_PATH, columns=["year", "product_group", "relief"])
        drift = compute_drift_report(df)

    return {
        **stats,
        "total_regulations": reg_total,
        "regulations_by_name": reg_counts,
        "by_tag": eda.get("by_tag", []),
        "by_length_bucket": eda.get("by_length_bucket", []),
        "drift": drift,
        "fairness": load_fairness_audit(),
        "latency": latency_monitor.summary(),
    }


def get_models_metrics() -> dict[str, Any]:
    return {
        "relief_prediction": _read_json_if_exists(ARTIFACTS_DIR / "reports" / "relief_prediction_evaluation.json"),
        "complaint_classification": _read_json_if_exists(ARTIFACTS_DIR / "reports" / "complaint_classification_evaluation.json"),
        "rag_evaluation": _read_json_if_exists(ARTIFACTS_DIR / "evaluation" / "rag_evaluation.json"),
        "safety_evaluation": _read_json_if_exists(ARTIFACTS_DIR / "evaluation" / "safety_evaluation.json"),
        "multi_tool_evaluation": _read_json_if_exists(ARTIFACTS_DIR / "evaluation" / "multi_tool_evaluation.json"),
        "fairness_audit": load_fairness_audit(),
    }
