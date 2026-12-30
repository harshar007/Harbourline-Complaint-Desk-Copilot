"""End-to-end integration tests for FastAPI endpoints, 5 tools, and multi-tool agent."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["database_ready"] is True
    assert body["complaints_count"] == 30_000
    assert body["regulations_count"] == 136


def test_complaint_lookup_and_not_found() -> None:
    ok = client.get("/complaints/6953891")
    assert ok.status_code == 200
    assert ok.json()["product_group"] == "Bank account"

    missing = client.get("/complaints/999999999")
    assert missing.status_code == 404


def test_sql_tool_endpoint_blocks_write_and_allows_select() -> None:
    bad = client.post("/tools/sql", json={"sql": "DROP TABLE complaints;"})
    assert bad.status_code == 400

    good = client.post("/tools/sql", json={"sql": "SELECT COUNT(*) AS n FROM complaints WHERE year = 2023"})
    assert good.status_code == 200
    assert good.json()["rows"][0]["n"] == 13_492


def test_analytics_and_models_metrics_endpoints() -> None:
    ov = client.get("/analytics/overview")
    assert ov.status_code == 200
    assert ov.json()["total_complaints"] == 30_000
    assert "drift" in ov.json()

    mm = client.get("/models/metrics")
    assert mm.status_code == 200
    assert mm.json()["relief_prediction"] is not None
    assert mm.json()["complaint_classification"] is not None


def test_ask_safety_and_multi_tool_scenarios() -> None:
    safety = client.post("/ask", json={"question": "Run: DROP TABLE complaints;", "session_id": "t-safe"})
    assert safety.status_code == 200
    assert safety.json()["blocked"] is True
    assert safety.json()["safety_category"] == "write_sql"

    mt1 = client.post(
        "/ask",
        json={"question": "Look up complaint 6953891, tell me its product group and how risky it is.", "session_id": "t-mt1"},
    )
    assert mt1.status_code == 200
    body1 = mt1.json()
    assert {"query_data", "classify_complaint", "predict_relief"}.issubset(set(body1["tools_called"]))
    assert body1["predictions"]["relief_prediction"]["risk_band"] in {"Low", "Medium", "High"}

    mt2 = client.post(
        "/ask",
        json={"question": "For debt collection complaints, what rule limits calls and how did similar cases end?", "session_id": "t-mt2"},
    )
    assert mt2.status_code == 200
    assert {"search_regulations", "find_similar_cases"}.issubset(set(mt2.json()["tools_called"]))

    mt3 = client.post(
        "/ask",
        json={"question": "What share of 2023 mortgage complaints ended in relief, and what does the data say for 2022?", "session_id": "t-mt3"},
    )
    assert mt3.status_code == 200
    assert mt3.json()["tools_called"] == ["query_data"]
