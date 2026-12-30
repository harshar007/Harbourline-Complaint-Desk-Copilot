"""Tool 1: predict_relief — ML relief probability + risk band + SHAP explanations."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from backend.app.core.exceptions import ComplaintNotFoundError
from backend.app.database.connection import get_db_session
from backend.app.database.repositories.complaint_repository import ComplaintRepository
from backend.app.ml.relief_prediction.predict import get_relief_predictor


def run_predict_relief(complaint_id: int, top_k_reasons: int = 5) -> dict[str, Any]:
    """Core callable logic for predicting relief on a complaint ID from SQL."""
    with get_db_session() as session:
        repo = ComplaintRepository(session)
        row = repo.get_by_id(int(complaint_id))
        if row is None:
            raise ComplaintNotFoundError(f"Complaint {complaint_id} not found in database.")
        record = {
            "complaint_id": row.complaint_id,
            "date_received": row.date_received,
            "month": row.month,
            "day_of_week": row.day_of_week,
            "product": row.product,
            "product_group": row.product_group,
            "sub_product": row.sub_product,
            "issue": row.issue,
            "sub_issue": row.sub_issue,
            "narrative": row.narrative,
            "narrative_words": row.narrative_words,
            "company": row.company,
            "state": row.state,
            "tags": row.tags,
        }

    predictor = get_relief_predictor()
    prediction = predictor.predict_record(record, top_k_reasons=top_k_reasons)
    prediction["issue"] = record["issue"]
    prediction["sub_issue"] = record["sub_issue"]
    prediction["product_group"] = record["product_group"]
    prediction["date_received"] = record["date_received"]
    prediction["company"] = record["company"]
    prediction["sources"] = ["complaints table", f"relief model ({prediction['model_name']}) + SHAP"]
    return prediction


@tool
def predict_relief(complaint_id: int) -> dict[str, Any]:
    """Predict the likelihood (probability, risk band, and top SHAP reasons) that a complaint receives monetary or non-monetary relief."""
    return run_predict_relief(int(complaint_id))
