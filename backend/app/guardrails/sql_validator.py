"""Strict read-only SQL validator permitting SELECT / WITH ... SELECT queries only."""

from __future__ import annotations

import re

from backend.app.core.exceptions import UnsafeSQLError

ALLOWED_TABLES = frozenset({"complaints", "regulations"})

FORBIDDEN_KEYWORDS = frozenset({
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "REPLACE",
    "TRUNCATE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "VACUUM",
    "REINDEX",
    "GRANT",
    "REVOKE",
    "EXEC",
    "EXECUTE",
    "MERGE",
    "INTO",
    "LOAD_EXTENSION",
})

_COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_COMMENT_LINE_RE = re.compile(r"--[^\n]*")
_STRING_LITERAL_RE = re.compile(r"'(?:''|[^'])*'")
_WORD_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_TABLE_REF_RE = re.compile(r"\b(?:FROM|JOIN)\s+([`\"\[]?[A-Za-z_][A-Za-z0-9_]*[`\"\]]?)", re.IGNORECASE)


def validate_read_only_sql(sql: str, *, max_rows: int = 200) -> str:
    """Validate SQL is a single read-only SELECT statement against allowed tables."""
    if not sql or not sql.strip():
        raise UnsafeSQLError("SQL query is empty.")

    cleaned = _COMMENT_BLOCK_RE.sub(" ", sql)
    cleaned = _COMMENT_LINE_RE.sub(" ", cleaned).strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    if ";" in cleaned:
        raise UnsafeSQLError("Multiple SQL statements are not allowed; only a single SELECT query is permitted.")

    # Strip string literals before keyword inspection so values like 'DROP' in text filters don't false-positive.
    inspectable = _STRING_LITERAL_RE.sub("''", cleaned)
    tokens = [t.upper() for t in _WORD_RE.findall(inspectable)]
    if not tokens:
        raise UnsafeSQLError("SQL query contains no recognizable tokens.")

    if tokens[0] not in {"SELECT", "WITH"}:
        raise UnsafeSQLError(f"Only read-only SELECT queries are allowed (rejected statement starting with {tokens[0]}).")

    blocked = sorted(set(tokens).intersection(FORBIDDEN_KEYWORDS))
    if blocked:
        raise UnsafeSQLError(
            f"Unsafe SQL keyword(s) rejected: {', '.join(blocked)}. Only read-only SELECT queries are allowed."
        )

    # Disallow SQLite metadata tables
    if "SQLITE_MASTER" in tokens or "SQLITE_SCHEMA" in tokens:
        raise UnsafeSQLError("Access to internal SQLite metadata tables is not allowed.")

    # Verify table references are strictly allowed tables or CTE names
    cte_names: set[str] = set()
    if tokens[0] == "WITH":
        for match in re.finditer(r"(?:\bWITH|,)\s+([A-Za-z_][A-Za-z0-9_]*)\s+AS\s*\(", inspectable, re.IGNORECASE):
            cte_names.add(match.group(1).lower())

    for ref in _TABLE_REF_RE.findall(inspectable):
        table_name = ref.strip('`"[]').lower()
        if table_name not in ALLOWED_TABLES and table_name not in cte_names:
            raise UnsafeSQLError(
                f"Table {table_name!r} is not allowed. Permitted tables: {', '.join(sorted(ALLOWED_TABLES))}."
            )

    # Enforce row cap when no LIMIT clause is present and query is not a pure aggregate
    if "LIMIT" not in tokens and max_rows > 0:
        cleaned = f"{cleaned} LIMIT {int(max_rows)}"

    return cleaned
