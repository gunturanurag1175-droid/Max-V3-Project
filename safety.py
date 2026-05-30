"""
Safety and approval gate for risky actions.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Optional


RISKY_ACTIONS = {"power", "email_send", "calendar_create"}

_CONFIRM_PATTERNS = (
    r"^\s*(confirm|yes|yep|proceed|go ahead|do it|send it|approve)\s*$",
)
_CANCEL_PATTERNS = (
    r"^\s*(cancel|no|stop|abort|never mind|dismiss)\s*$",
)


@dataclass
class PendingAction:
    action: str
    query: str
    summary: str
    created_at: float


class SafetyGate:
    def __init__(self, ttl_seconds: int = 120) -> None:
        self._ttl_seconds = ttl_seconds
        self._pending: Optional[PendingAction] = None

    @staticmethod
    def needs_approval(action: str) -> bool:
        return action in RISKY_ACTIONS

    def set_pending(self, action: str, query: str, summary: str) -> None:
        self._pending = PendingAction(
            action=action,
            query=query,
            summary=summary.strip() or action,
            created_at=time.time(),
        )

    def clear(self) -> None:
        self._pending = None

    def get_pending(self) -> Optional[PendingAction]:
        pending = self._pending
        if pending is None:
            return None
        if (time.time() - pending.created_at) > self._ttl_seconds:
            self._pending = None
            return None
        return pending

    def classify_control_text(self, text: str) -> Optional[str]:
        lowered = (text or "").strip().lower()
        if not lowered:
            return None

        if any(re.match(p, lowered) for p in _CONFIRM_PATTERNS):
            return "confirm"
        if any(re.match(p, lowered) for p in _CANCEL_PATTERNS):
            return "cancel"
        return None

