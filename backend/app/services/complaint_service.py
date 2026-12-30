"""Complaint lookup and search service."""

from __future__ import annotations

from typing import Any

from backend.app.database.connection import get_db_session
from backend.app.database.repositories.complaint_repository import ComplaintRepository
from backend.app.guardrails.privacy import mask_pii


def serialize_complaint(row: Any, *, include_full_narrative: bool = True) -> dict[str, Any]:
    narrative = mask_pii(row.narrative)
    return {
        "complaint_id": row.complaint_id,
        "date_received": row.date_received,
        "year": row.year,
        "split": row.split,
        "product": row.product,
        "product_group": row.product_group,
        "sub_product": row.sub_product,
        "issue": row.issue,
        "sub_issue": row.sub_issue,
        "company": row.company,
        "state": row.state,
        "tags": row.tags,
        "narrative_words": row.narrative_words,
        "narrative": narrative if include_full_narrative else (narrative[:240] + ("..." if len(narrative) > 240 else "")),
        "company_response": row.company_response,
        "relief": row.relief,
    }


def get_complaint_by_id(complaint_id: int) -> dict[str, Any] | None:
    with get_db_session() as session:
        row = ComplaintRepository(session).get_by_id(int(complaint_id))
        return serialize_complaint(row) if row is not None else None


def search_complaints(
    *,
    product_group: str | None = None,
    year: int | None = None,
    query: str | None = None,
    limit: int = 25,
    offset: int = 0,
) -> list[dict[str, Any]]:
    with get_db_session() as session:
        rows = ComplaintRepository(session).search(
            product_group=product_group,
            year=year,
            query=query,
            limit=limit,
            offset=offset,
        )
        return [serialize_complaint(r, include_full_narrative=False) for r in rows]
