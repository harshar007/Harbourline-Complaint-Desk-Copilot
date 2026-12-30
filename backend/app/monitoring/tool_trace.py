"""Tool trace entry helper for observable AI agent execution."""

from __future__ import annotations

from typing import Any


def record_trace(
    tool: str,
    arguments: dict[str, Any],
    result_summary: str,
    latency_ms: float,
    *,
    status: str = "ok",
) -> dict[str, Any]:
    return {
        "tool": tool,
        "arguments": arguments,
        "result_summary": result_summary,
        "latency_ms": round(float(latency_ms), 2),
        "status": status,
    }
