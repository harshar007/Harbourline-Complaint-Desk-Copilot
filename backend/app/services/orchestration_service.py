"""Service wrapper for HarbourlineAgent."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from backend.app.agent.agent import HarbourlineAgent


@lru_cache(maxsize=1)
def get_agent() -> HarbourlineAgent:
    return HarbourlineAgent()


def ask_assistant(question: str, session_id: str = "default") -> dict[str, Any]:
    return get_agent().ask(question, session_id=session_id)
