"""Short-term conversational memory keyed by session_id."""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from threading import Lock
from typing import Any


@dataclass
class SessionState:
    turns: deque[dict[str, str]] = field(default_factory=lambda: deque(maxlen=6))
    last_complaint_id: int | None = None
    last_product_group: str | None = None


class ConversationMemoryStore:
    """Thread-safe bounded in-memory store for multi-turn follow-up context."""

    def __init__(self, max_sessions: int = 200, max_turns: int = 6) -> None:
        self.max_sessions = max_sessions
        self.max_turns = max_turns
        self._sessions: OrderedDict[str, SessionState] = OrderedDict()
        self._lock = Lock()

    def get(self, session_id: str) -> SessionState:
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                state = SessionState(turns=deque(maxlen=self.max_turns))
                self._sessions[session_id] = state
            else:
                self._sessions.move_to_end(session_id)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
            return state

    def add_turn(
        self,
        session_id: str,
        user_question: str,
        assistant_answer: str,
        *,
        complaint_id: int | None = None,
        product_group: str | None = None,
    ) -> None:
        with self._lock:
            state = self._sessions.setdefault(
                session_id, SessionState(turns=deque(maxlen=self.max_turns))
            )
            state.turns.append({"role": "user", "content": user_question})
            state.turns.append({"role": "assistant", "content": assistant_answer})
            if complaint_id is not None:
                state.last_complaint_id = int(complaint_id)
            if product_group:
                state.last_product_group = product_group
            self._sessions.move_to_end(session_id)

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        return list(self.get(session_id).turns)

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def to_metadata(self, session_id: str) -> dict[str, Any]:
        state = self.get(session_id)
        return {
            "session_id": session_id,
            "turn_count": len(state.turns),
            "last_complaint_id": state.last_complaint_id,
            "last_product_group": state.last_product_group,
        }


memory_store = ConversationMemoryStore()
