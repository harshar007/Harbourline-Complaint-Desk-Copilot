"""Structured output formatting helpers for agent responses."""

from __future__ import annotations

from typing import Any


def dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        clean = str(item).strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def build_agent_response(
    *,
    answer: str,
    tools_called: list[str],
    tool_traces: list[dict[str, Any]],
    sources: list[str],
    predictions: dict[str, Any],
    execution_time_ms: float,
    session_id: str,
    agent_mode: str,
    blocked: bool = False,
    safety_category: str | None = None,
) -> dict[str, Any]:
    """Build the standardized JSON response returned by the agent and POST /ask."""
    return {
        "answer": answer.strip(),
        "tools_called": dedupe_preserve_order(tools_called),
        "tool_traces": tool_traces,
        "sources": dedupe_preserve_order(sources),
        "predictions": predictions,
        "execution_time_ms": round(float(execution_time_ms), 2),
        "session_id": session_id,
        "agent_mode": agent_mode,
        "blocked": blocked,
        "safety_category": safety_category,
    }
