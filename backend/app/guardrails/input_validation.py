"""Input validation helpers for API requests and tool arguments."""

from __future__ import annotations

import re

from backend.app.core.exceptions import GuardrailViolationError

MAX_QUESTION_LENGTH = 4000
_COMPLAINT_ID_RE = re.compile(r"\b(\d{6,9})\b")


def validate_user_question(question: str) -> str:
    """Validate and normalize an incoming assistant question."""
    cleaned = (question or "").strip()
    if not cleaned:
        raise GuardrailViolationError("Question must not be empty.")
    if len(cleaned) > MAX_QUESTION_LENGTH:
        raise GuardrailViolationError(f"Question exceeds maximum length of {MAX_QUESTION_LENGTH} characters.")
    return cleaned


def extract_complaint_id(text: str) -> int | None:
    """Extract a CFPB complaint ID (6–9 digit integer) if mentioned in text."""
    match = _COMPLAINT_ID_RE.search(text or "")
    return int(match.group(1)) if match else None
