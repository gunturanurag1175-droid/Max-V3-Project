"""
Local notes connector (filesystem-backed).
Acts as a destination API abstraction for note creation.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from connectors.base import BaseConnector, ConnectorResult


class LocalNotesConnector(BaseConnector):
    def __init__(self, notes_file: Optional[Path] = None) -> None:
        self._path = notes_file or (Path(__file__).resolve().parents[1] / "notes_store.jsonl")
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def create_note(self, content: str, title: str = "") -> ConnectorResult:
        text = (content or "").strip()
        if not text:
            return ConnectorResult(
                ok=False,
                message="Cannot create an empty note.",
                error="empty_note",
            )

        payload = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "title": title.strip(),
            "content": text,
        }

        try:
            with self._path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            return ConnectorResult(
                ok=True,
                message="Note saved.",
                data={"path": str(self._path)},
            )
        except Exception as exc:
            return ConnectorResult(
                ok=False,
                message="Failed to save note.",
                error=str(exc),
            )

