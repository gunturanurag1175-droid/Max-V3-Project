"""
Process/session tracking primitives for M.A.X.

Keeps an in-memory registry of active apps so close/stop commands can use
context such as "close it" safely.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Dict, Optional


@dataclass
class SessionRecord:
    app_name: str
    session_type: str
    process_name: str = ""
    status: str = "running"
    metadata: Dict[str, Any] = field(default_factory=dict)
    started_at: float = field(default_factory=time.time)
    last_active_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": self.session_type,
            "status": self.status,
            "metadata": dict(self.metadata),
            "started_at": self.started_at,
            "last_active_at": self.last_active_at,
        }
        if self.process_name:
            payload["process"] = self.process_name
        return payload


class ActiveProcessRegistry:
    """Thread-safe app/session registry."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._sessions: dict[str, SessionRecord] = {}
        self._last_active: Optional[str] = None

    def register(
        self,
        app_name: str,
        *,
        session_type: str,
        process_name: str = "",
        status: str = "running",
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        key = (app_name or "").strip().lower()
        if not key:
            return

        now = time.time()
        with self._lock:
            existing = self._sessions.get(key)
            if existing:
                existing.session_type = session_type or existing.session_type
                existing.status = status or existing.status
                if process_name:
                    existing.process_name = process_name
                if metadata:
                    existing.metadata.update(metadata)
                existing.last_active_at = now
            else:
                existing = SessionRecord(
                    app_name=key,
                    session_type=session_type,
                    process_name=process_name,
                    status=status or "running",
                    metadata=dict(metadata or {}),
                    started_at=now,
                    last_active_at=now,
                )
                self._sessions[key] = existing

            self._last_active = key

    def set_status(self, app_name: str, status: str) -> None:
        key = (app_name or "").strip().lower()
        if not key:
            return

        with self._lock:
            record = self._sessions.get(key)
            if not record:
                return
            record.status = status or record.status
            record.last_active_at = time.time()
            self._last_active = key

    def touch(self, app_name: str) -> None:
        key = (app_name or "").strip().lower()
        if not key:
            return

        with self._lock:
            record = self._sessions.get(key)
            if not record:
                return
            record.last_active_at = time.time()
            self._last_active = key

    def remove(self, app_name: str) -> None:
        key = (app_name or "").strip().lower()
        if not key:
            return

        with self._lock:
            removed = self._sessions.pop(key, None)
            if removed and self._last_active == key:
                self._last_active = self._most_recent_key_locked()

    def get(self, app_name: str) -> Optional[SessionRecord]:
        key = (app_name or "").strip().lower()
        if not key:
            return None
        with self._lock:
            return self._sessions.get(key)

    def last_active_app(self) -> Optional[str]:
        with self._lock:
            if self._last_active and self._last_active in self._sessions:
                return self._last_active
            return self._most_recent_key_locked()

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {name: rec.to_dict() for name, rec in self._sessions.items()}

    def _most_recent_key_locked(self) -> Optional[str]:
        if not self._sessions:
            return None
        return max(
            self._sessions.items(),
            key=lambda item: item[1].last_active_at,
        )[0]

