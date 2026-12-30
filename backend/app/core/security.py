"""Security helpers: secret redaction and safe text handling."""

from __future__ import annotations

import re

_SECRET_PATTERNS = (
    re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"),
    re.compile(r"(sk-[0-9A-Za-z\-_]{20,})"),
)


def redact_secrets(text: str) -> str:
    """Redact accidental API key tokens from logs or error messages."""
    redacted = text
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED_API_KEY]", redacted)
    return redacted
