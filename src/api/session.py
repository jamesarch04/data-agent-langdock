"""Lightweight in-memory session state for tool call round-trips.

When we emit a display_chart tool call, Langdock executes it and calls us back
with the result. We need to remember what final text to send in that callback.
Sessions are keyed by conversation ID (from Langdock's x-conversation-id header)
and expire after a TTL.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

SESSION_TTL_SECONDS = 300  # 5 minutes


@dataclass
class SessionState:
    """Per-conversation state held between tool-call round-trips."""

    pending_chart: bool = False
    created_at: float = field(default_factory=time.time)

    @property
    def expired(self) -> bool:
        return (time.time() - self.created_at) > SESSION_TTL_SECONDS


class SessionStore:
    """Simple dict-backed session store with TTL cleanup."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}

    def get(self, conversation_id: str) -> SessionState | None:
        self._cleanup()
        return self._sessions.get(conversation_id)

    def set(self, conversation_id: str, state: SessionState) -> None:
        self._cleanup()
        self._sessions[conversation_id] = state

    def remove(self, conversation_id: str) -> None:
        self._sessions.pop(conversation_id, None)

    def _cleanup(self) -> None:
        expired = [k for k, v in self._sessions.items() if v.expired]
        for k in expired:
            del self._sessions[k]
