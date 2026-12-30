"""Preprocessing and PII masking for similar historical complaint indexing."""

from __future__ import annotations

from backend.app.guardrails.privacy import mask_pii


def prepare_case_text(narrative: str, *, max_words: int = 200) -> str:
    """Mask PII and truncate long narratives for focused semantic case retrieval."""
    masked = mask_pii(str(narrative or ""))
    words = masked.split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])
