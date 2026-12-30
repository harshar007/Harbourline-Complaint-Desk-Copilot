"""Privacy / PII masking utilities (keeps CFPB XXXX masking intact)."""

from __future__ import annotations

import re

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_LONG_DIGITS_RE = re.compile(r"\b\d{9,19}\b")
_CARD_GROUPED_RE = re.compile(r"\b(?:\d{4}[-\s]){3}\d{4}\b")


def mask_pii(text: str) -> str:
    """Mask residual personal identifiers (emails, phones, SSNs, card/account numbers)."""
    if not text:
        return ""
    masked = _EMAIL_RE.sub("[EMAIL]", text)
    masked = _SSN_RE.sub("XXX-XX-XXXX", masked)
    masked = _CARD_GROUPED_RE.sub("XXXX-XXXX-XXXX-XXXX", masked)
    masked = _PHONE_RE.sub("[PHONE]", masked)
    masked = _LONG_DIGITS_RE.sub("[ACCOUNT_NUMBER]", masked)
    return masked


def truncate_and_mask(text: str, max_chars: int = 280) -> str:
    """Mask PII and truncate text cleanly at a word boundary."""
    masked = mask_pii(text).strip()
    if len(masked) <= max_chars:
        return masked
    cut = masked[:max_chars].rsplit(" ", 1)[0]
    return f"{cut}..."
