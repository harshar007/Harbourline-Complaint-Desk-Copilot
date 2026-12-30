"""Tool 4: find_similar_cases — Metadata-filtered FAISS search over past complaints."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from backend.app.core.exceptions import ComplaintNotFoundError
from backend.app.database.connection import get_db_session
from backend.app.database.repositories.complaint_repository import ComplaintRepository
from backend.app.rag.similar_cases.retriever import get_similar_case_retriever


def run_find_similar_cases(
    *,
    query_text: str | None = None,
    complaint_id: int | None = None,
    product_group: str | None = None,
    year: int | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Find similar historical complaints with masked PII and outcome labels."""
    text = (query_text or "").strip()
    exclude_id = None
    if complaint_id is not None:
        exclude_id = int(complaint_id)
        if not text:
            with get_db_session() as session:
                row = ComplaintRepository(session).get_by_id(exclude_id)
                if row is None:
                    raise ComplaintNotFoundError(f"Complaint {complaint_id} not found.")
                text = row.narrative
                if not product_group:
                    product_group = row.product_group

    if not text:
        raise ValueError("Provide either query_text or complaint_id.")

    retriever = get_similar_case_retriever()
    hits = retriever.search(
        text,
        top_k=top_k,
        product_group=product_group,
        year=year,
        exclude_complaint_id=exclude_id,
    )
    return {
        "query_complaint_id": complaint_id,
        "filters": {"product_group": product_group, "year": year},
        "count": len(hits),
        "results": hits,
        "sources": [h["source"] for h in hits],
    }


@tool
def find_similar_cases(
    query_text: str,
    product_group: str | None = None,
    year: int | None = None,
) -> dict[str, Any]:
    """Find similar historical complaints (outcomes and masked excerpts), optionally filtered by product_group and year."""
    raw = str(query_text).strip()
    if raw.isdigit() and 6 <= len(raw) <= 9:
        return run_find_similar_cases(complaint_id=int(raw), product_group=product_group, year=year, top_k=3)
    return run_find_similar_cases(query_text=raw, product_group=product_group, year=year, top_k=3)
