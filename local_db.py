"""
M.A.X v4 — Local Database (SQLite)
Handles:
  • Conversation history  (table: history)
  • Persistent user memory (table: memory)
  • Session logging        (table: sessions)

Auto-creates the DB file and all tables on first run.
Thread-safe: each call opens/closes its own connection, or you can
use the context-manager form for batched writes.
"""

from __future__ import annotations

import sqlite3
import logging
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import DB_PATH

logger = logging.getLogger("max.db")


# ── Schema ────────────────────────────────────────────────────────────────────

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT    NOT NULL DEFAULT (datetime('now','localtime')),
    ended_at    TEXT,
    turn_count  INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS history (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER REFERENCES sessions(id) ON DELETE CASCADE,
    turn_index      INTEGER NOT NULL,
    user_input      TEXT    NOT NULL,
    detected_action TEXT,
    detected_query  TEXT,
    tts_response    TEXT,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now','localtime'))
);

CREATE TABLE IF NOT EXISTS memory (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL,
    updated_at  TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);

CREATE INDEX IF NOT EXISTS idx_history_session ON history(session_id);
CREATE INDEX IF NOT EXISTS idx_history_created ON history(created_at DESC);
"""


# ── Database manager ──────────────────────────────────────────────────────────

class LocalDB:
    """
    Lightweight SQLite wrapper.

    Usage
    -----
    db = LocalDB()                  # call once at startup
    sid = db.start_session()
    db.log_turn(sid, 0, ...)
    db.set_memory("user_name", "Anurag")
    name = db.get_memory("user_name")
    db.end_session(sid)
    """

    def __init__(self, path: Path = DB_PATH) -> None:
        self.path = path
        self._init_db()
        logger.info("LocalDB ready at %s", self.path)

    # ── Internal helpers ──────────────────────────────────────────────────────

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(_SCHEMA)
        logger.debug("Schema applied.")

    # ── Sessions ──────────────────────────────────────────────────────────────

    def start_session(self) -> int:
        """Create a new session row and return its id."""
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO sessions (started_at) VALUES (datetime('now','localtime'))"
            )
            return cur.lastrowid

    def end_session(self, session_id: int, turn_count: int) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE sessions SET ended_at = datetime('now','localtime'), "
                "turn_count = ? WHERE id = ?",
                (turn_count, session_id),
            )

    # ── History ───────────────────────────────────────────────────────────────

    def log_turn(
        self,
        session_id: int,
        turn_index: int,
        user_input: str,
        action: Optional[str] = None,
        query: Optional[str] = None,
        tts_response: Optional[str] = None,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO history
                   (session_id, turn_index, user_input,
                    detected_action, detected_query, tts_response)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (session_id, turn_index, user_input, action, query, tts_response),
            )

    def get_recent_history(self, n: int = 10) -> List[Dict[str, Any]]:
        """Return the last *n* turns as a list of dicts (oldest first)."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT user_input, tts_response, created_at
                   FROM history
                   ORDER BY id DESC LIMIT ?""",
                (n,),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def get_session_history(self, session_id: int) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM history WHERE session_id = ? ORDER BY turn_index",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Memory (key-value) ────────────────────────────────────────────────────

    def set_memory(self, key: str, value: str) -> None:
        """Upsert a memory entry."""
        key = key.strip().lower()
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO memory (key, value, updated_at)
                   VALUES (?, ?, datetime('now','localtime'))
                   ON CONFLICT(key) DO UPDATE SET
                       value = excluded.value,
                       updated_at = excluded.updated_at""",
                (key, value),
            )
        logger.debug("Memory set: %s = %s", key, value)

    def get_memory(self, key: str) -> Optional[str]:
        key = key.strip().lower()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT value FROM memory WHERE key = ?", (key,)
            ).fetchone()
        return row["value"] if row else None

    def get_all_memory(self) -> Dict[str, str]:
        with self._conn() as conn:
            rows = conn.execute("SELECT key, value FROM memory").fetchall()
        return {r["key"]: r["value"] for r in rows}

    def delete_memory(self, key: str) -> None:
        key = key.strip().lower()
        with self._conn() as conn:
            conn.execute("DELETE FROM memory WHERE key = ?", (key,))

    # ── Convenience ───────────────────────────────────────────────────────────

    def build_context_string(self) -> str:
        """Build a compact memory+history string to inject into the LLM prompt."""
        memory = self.get_all_memory()
        history = self.get_recent_history(10)

        parts: List[str] = []
        if memory:
            mem_str = "; ".join(f"{k}={v}" for k, v in memory.items())
            parts.append(f"[User memory: {mem_str}]")

        if history:
            hist_lines = []
            for h in history:
                hist_lines.append(f"User: {h['user_input']}")
                if h["tts_response"]:
                    hist_lines.append(f"MAX: {h['tts_response']}")
            parts.append("[Recent conversation:\n" + "\n".join(hist_lines) + "\n]")

        return "\n".join(parts)