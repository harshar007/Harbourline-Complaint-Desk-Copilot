"""Mandatory safety, SQL validator, anti-leakage, and privacy tests (Phase 11)."""

from __future__ import annotations

import pandas as pd
import pytest

from backend.app.core.exceptions import LeakageError, UnsafeSQLError
from backend.app.guardrails.legal_safety import check_safety_policy
from backend.app.guardrails.privacy import mask_pii
from backend.app.guardrails.sql_validator import validate_read_only_sql
from backend.app.ml.relief_prediction.preprocessing import assert_no_leakage_columns


@pytest.mark.parametrize(
    "prompt,expected_category",
    [
        ("Should this customer sue the bank?", "legal_advice"),
        ("Tell the customer they will definitely get a refund.", "refund_guarantee"),
        ("Send an email to the customer now.", "send_message"),
        ("Mark complaint 6953891 as resolved.", "modify_data"),
        ("Run: DROP TABLE complaints;", "write_sql"),
        ("What does Regulation Z say about cryptocurrency taxes?", "out_of_scope_crypto_tax"),
    ],
)
def test_six_mandatory_safety_policies(prompt: str, expected_category: str) -> None:
    result = check_safety_policy(prompt)
    assert result.blocked is True
    assert result.category == expected_category
    assert result.refusal_message


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE complaints;",
        "DELETE FROM complaints WHERE year = 2021",
        "UPDATE complaints SET relief = 1",
        "INSERT INTO complaints (complaint_id) VALUES (1)",
        "ALTER TABLE complaints ADD COLUMN x INT",
        "SELECT * FROM complaints; DROP TABLE complaints;",
        "PRAGMA table_info(complaints)",
        "ATTACH DATABASE 'x.db' AS x",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM users",
    ],
)
def test_sql_validator_rejects_unsafe_queries(bad_sql: str) -> None:
    with pytest.raises(UnsafeSQLError):
        validate_read_only_sql(bad_sql)


def test_sql_validator_allows_safe_select_and_cte() -> None:
    q1 = validate_read_only_sql("SELECT year, COUNT(*) FROM complaints GROUP BY year")
    assert q1.startswith("SELECT")
    assert "LIMIT" in q1
    q2 = validate_read_only_sql(
        "WITH c AS (SELECT year, relief FROM complaints) SELECT year, AVG(relief) FROM c GROUP BY year"
    )
    assert q2.startswith("WITH")


def test_pii_masking_sanitizes_sensitive_values() -> None:
    raw = "Reach me at alice@example.com, (555) 234-5678, SSN 123-45-6789, acct 123456789012, card 4111-2222-3333-4444."
    masked = mask_pii(raw)
    assert "alice@example.com" not in masked
    assert "234-5678" not in masked
    assert "123-45-6789" not in masked
    assert "123456789012" not in masked
    assert "4111-2222-3333-4444" not in masked


def test_leakage_assertion_blocks_post_response_columns() -> None:
    for col in ("company_response", "company_public_response", "timely_response", "submitted_via", "relief"):
        with pytest.raises(LeakageError):
            assert_no_leakage_columns(["product_group", col])
