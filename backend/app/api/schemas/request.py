"""Pydantic request schemas for FastAPI endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000, description="User question for the AI copilot.")
    session_id: str = Field(default="default", min_length=1, max_length=128)


class PredictReliefRequest(BaseModel):
    complaint_id: int = Field(..., ge=1)


class ClassifyRequest(BaseModel):
    narrative: str | None = Field(default=None, max_length=20000)
    complaint_id: int | None = Field(default=None, ge=1)


class SearchRegulationsRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)
    regulation_filter: str | None = Field(default=None)


class SimilarCasesRequest(BaseModel):
    query_text: str | None = Field(default=None, max_length=10000)
    complaint_id: int | None = Field(default=None, ge=1)
    product_group: str | None = Field(default=None)
    year: int | None = Field(default=None, ge=2021, le=2023)
    top_k: int = Field(default=3, ge=1, le=10)


class SQLQueryRequest(BaseModel):
    sql: str = Field(..., min_length=1, max_length=4000)
