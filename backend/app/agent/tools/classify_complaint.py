"""Tool 2: classify_complaint — Deep learning/NLP product group classifier."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from backend.app.core.exceptions import ComplaintNotFoundError
from backend.app.database.connection import get_db_session
from backend.app.database.repositories.complaint_repository import ComplaintRepository
from backend.app.ml.complaint_classification.predict import get_complaint_classifier


def run_classify_complaint(
    *,
    narrative: str | None = None,
    complaint_id: int | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Classify either free-text narrative or an existing complaint by ID."""
    source_label = "provided text"
    text = (narrative or "").strip()
    if not text and complaint_id is not None:
        with get_db_session() as session:
            row = ComplaintRepository(session).get_by_id(int(complaint_id))
            if row is None:
                raise ComplaintNotFoundError(f"Complaint {complaint_id} not found.")
            text = row.narrative
            source_label = f"complaints table (#{complaint_id})"
    if not text:
        raise ValueError("Provide either complaint text or a valid complaint_id.")

    classifier = get_complaint_classifier()
    result = classifier.classify(text, top_k=top_k)
    result["complaint_id"] = complaint_id
    result["sources"] = [source_label, f"classifier ({result['model_name']})"]
    return result


@tool
def classify_complaint(narrative_or_id: str) -> dict[str, Any]:
    """Classify a banking complaint narrative (or numeric complaint_id) into one of the 7 canonical product groups."""
    raw = str(narrative_or_id).strip()
    if raw.isdigit() and 6 <= len(raw) <= 9:
        return run_classify_complaint(complaint_id=int(raw))
    return run_classify_complaint(narrative=raw)
