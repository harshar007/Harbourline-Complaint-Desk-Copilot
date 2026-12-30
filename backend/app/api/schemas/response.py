"""Pydantic response schemas for FastAPI endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ToolTraceItem(BaseModel):
    tool: str
    arguments: dict[str, Any]
    result_summary: str
    latency_ms: float
    status: str


class AskResponse(BaseModel):
    answer: str
    tools_called: list[str]
    tool_traces: list[ToolTraceItem]
    sources: list[str]
    predictions: dict[str, Any]
    execution_time_ms: float
    session_id: str
    agent_mode: str
    blocked: bool = False
    safety_category: str | None = None


class HealthResponse(BaseModel):
    status: str
    app_name: str
    database_ready: bool
    complaints_count: int
    regulations_count: int
    relief_model_ready: bool
    classifier_ready: bool
    regulations_index_ready: bool
    similar_cases_index_ready: bool
    llm_configured: bool
    agent_mode: str
