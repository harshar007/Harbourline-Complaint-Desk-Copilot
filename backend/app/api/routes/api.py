"""FastAPI route definitions for Harbourline Complaint Desk Copilot."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from backend.app.agent.tools.classify_complaint import run_classify_complaint
from backend.app.agent.tools.find_similar_cases import run_find_similar_cases
from backend.app.agent.tools.predict_relief import run_predict_relief
from backend.app.agent.tools.query_data import run_query_data
from backend.app.agent.tools.search_regulations import run_search_regulations
from backend.app.api.schemas.request import (
    AskRequest,
    ClassifyRequest,
    PredictReliefRequest,
    SQLQueryRequest,
    SearchRegulationsRequest,
    SimilarCasesRequest,
)
from backend.app.api.schemas.response import AskResponse, HealthResponse
from backend.app.core.config import get_settings
from backend.app.core.exceptions import (
    ArtifactMissingError,
    ComplaintNotFoundError,
    GuardrailViolationError,
    UnsafeSQLError,
)
from backend.app.database.connection import get_db_session
from backend.app.database.repositories.complaint_repository import ComplaintRepository
from backend.app.database.repositories.regulation_repository import RegulationRepository
from backend.app.services.analytics_service import get_analytics_overview, get_models_metrics
from backend.app.services.complaint_service import get_complaint_by_id, search_complaints
from backend.app.services.orchestration_service import ask_assistant

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    settings = get_settings()
    db_ready = False
    c_count = 0
    r_count = 0
    try:
        with get_db_session() as session:
            c_count = ComplaintRepository(session).count()
            r_count = RegulationRepository(session).count()
            db_ready = c_count > 0 and r_count > 0
    except Exception:
        db_ready = False

    relief_ready = (Path(settings.relief_model_dir) / "best_relief_model.joblib").exists()
    clf_ready = (Path(settings.classifier_model_dir) / "metadata.json").exists()
    reg_idx_ready = (Path(settings.regulations_index_dir) / "index.faiss").exists()
    case_idx_ready = (Path(settings.similar_cases_index_dir) / "index.faiss").exists()

    return HealthResponse(
        status="ok" if db_ready else "degraded",
        app_name=settings.app_name,
        database_ready=db_ready,
        complaints_count=c_count,
        regulations_count=r_count,
        relief_model_ready=relief_ready,
        classifier_ready=clf_ready,
        regulations_index_ready=reg_idx_ready,
        similar_cases_index_ready=case_idx_ready,
        llm_configured=settings.has_configured_llm_key,
        agent_mode="llm_tool_calling" if settings.has_configured_llm_key else "deterministic_router",
    )


@router.post("/ask", response_model=AskResponse, tags=["Assistant"])
def ask_endpoint(payload: AskRequest) -> dict[str, Any]:
    try:
        return ask_assistant(payload.question, session_id=payload.session_id)
    except GuardrailViolationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Assistant error: {exc}") from exc


@router.get("/complaints", tags=["Complaints"])
def list_complaints(
    product_group: str | None = Query(default=None),
    year: int | None = Query(default=None, ge=2021, le=2023),
    q: str | None = Query(default=None),
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    items = search_complaints(product_group=product_group, year=year, query=q, limit=limit, offset=offset)
    return {"count": len(items), "items": items}


@router.get("/complaints/{complaint_id}", tags=["Complaints"])
def complaint_detail(complaint_id: int) -> dict[str, Any]:
    record = get_complaint_by_id(complaint_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Complaint {complaint_id} not found.")
    return record


@router.get("/analytics/overview", tags=["Analytics"])
def analytics_overview() -> dict[str, Any]:
    return get_analytics_overview()


@router.get("/models/metrics", tags=["Models"])
def models_metrics() -> dict[str, Any]:
    return get_models_metrics()


@router.post("/tools/predict-relief", tags=["Tools"])
def tool_predict_relief(payload: PredictReliefRequest) -> dict[str, Any]:
    try:
        return run_predict_relief(payload.complaint_id)
    except ComplaintNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ArtifactMissingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/tools/classify", tags=["Tools"])
def tool_classify(payload: ClassifyRequest) -> dict[str, Any]:
    try:
        return run_classify_complaint(narrative=payload.narrative, complaint_id=payload.complaint_id)
    except ComplaintNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ArtifactMissingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/tools/search-regulations", tags=["Tools"])
def tool_search_regulations(payload: SearchRegulationsRequest) -> dict[str, Any]:
    try:
        return run_search_regulations(
            payload.query,
            top_k=payload.top_k,
            regulation_filter=payload.regulation_filter,
        )
    except ArtifactMissingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/tools/similar-cases", tags=["Tools"])
def tool_similar_cases(payload: SimilarCasesRequest) -> dict[str, Any]:
    try:
        return run_find_similar_cases(
            query_text=payload.query_text,
            complaint_id=payload.complaint_id,
            product_group=payload.product_group,
            year=payload.year,
            top_k=payload.top_k,
        )
    except ComplaintNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ArtifactMissingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/tools/sql", tags=["Tools"])
def tool_sql(payload: SQLQueryRequest) -> dict[str, Any]:
    try:
        return run_query_data(payload.sql)
    except UnsafeSQLError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
