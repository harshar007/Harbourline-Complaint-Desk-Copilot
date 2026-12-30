"""Tool 5: query_data — Strictly validated read-only SELECT SQL query tool."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool
from sqlalchemy import text

from backend.app.core.config import get_settings
from backend.app.database.connection import engine
from backend.app.guardrails.sql_validator import validate_read_only_sql


def run_query_data(sql: str, *, max_rows: int | None = None) -> dict[str, Any]:
    """Validate and execute a read-only SELECT SQL query against Harbourline SQL DB."""
    settings = get_settings()
    limit = max_rows if max_rows is not None else settings.max_query_rows
    safe_sql = validate_read_only_sql(sql, max_rows=limit)

    with engine.connect() as conn:
        # SQLite query-only pragma defense-in-depth (cannot write even if validator were bypassed)
        if conn.dialect.name == "sqlite":
            conn.execute(text("PRAGMA query_only = ON"))
        result = conn.execute(text(safe_sql))
        columns = list(result.keys())
        rows = [dict(zip(columns, r)) for r in result.fetchmany(limit)]

    return {
        "sql": safe_sql,
        "columns": columns,
        "row_count": len(rows),
        "rows": rows,
        "sources": ["SQL query on complaints/regulations database"],
    }


@tool
def query_data(sql: str) -> dict[str, Any]:
    """Run a read-only SELECT SQL query on `complaints` or `regulations` tables. Rejects INSERT/UPDATE/DELETE/DROP/ALTER."""
    return run_query_data(sql)
