"""
M.A.X v4 — Main Entry Point

Wires all modules together:
AudioPipeline → TextSplitter → LLMRouter → Handlers → TTSEngine → LocalDB

Run:
    python main.py
    python main.py --text "open youtube"    # text-only mode (no mic)
    python main.py --check                  # health-check and exit
"""

from __future__ import annotations

import argparse
import logging
import re
import signal
import sys
import time
from typing import Optional

# ── Configure logging before importing sub-modules ────────────────────────────
from config import CONFIG, LOG_PATH

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
    ],
)
logger = logging.getLogger("max.main")

# ── Project imports ───────────────────────────────────────────────────────────
from audio       import AudioPipeline
from handlers    import dispatch
from llm_router  import LLMRouter
from local_db    import LocalDB
from planner     import TaskPlanner
from safety      import PendingAction, SafetyGate
from text_splitter import split_commands
from tts import TTSEngine


# ══════════════════════════════════════════════════════════════════════════════
# Core Assistant class
# ══════════════════════════════════════════════════════════════════════════════

class MAXAssistant:
    """
    Orchestrates the full pipeline for one command at a time.

    The assistant is intentionally synchronous inside each command turn:
    1. Receive text (from mic or direct injection)
    2. Split compound commands
    3. Route each sub-command via LLM
    4. Execute handler
    5. Speak response
    6. Log to DB
    """

    def __init__(self) -> None:
        logger.info("Initialising M.A.X v4 …")
        self.db      = LocalDB()
        self.tts     = TTSEngine()
        self.router  = LLMRouter()
        self.planner = TaskPlanner()
        self.safety  = SafetyGate(ttl_seconds=180)
        self.audio   = AudioPipeline()

        self._session_id: int = self.db.start_session()
        self._turn: int       = 0
        self._running: bool   = False
        self._last_processed_action: str = ""

        logger.info("M.A.X v4 ready. Session %d.", self._session_id)

    # ── Public API ────────────────────────────────────────────────────────────

    def start_voice(self) -> None:
        """Start continuous voice listening loop (blocking until Ctrl-C)."""
        self._running = True

        # Greet
        user = self.db.get_memory("user_name") or CONFIG.user_name
        self.tts.speak(f"Hello {user}! M.A.X is online. Say 'MAX' to wake me up.")

        logger.info("Voice mode active. Listening…")
        self.audio.start(
            on_command=self._handle_command,
            can_listen=lambda: not self.tts.is_speaking,
        )

        try:
            while self._running:
                time.sleep(0.2)
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def run_text(self, text: str) -> str:
        """Process a single text command (no mic). Returns final TTS text."""
        response = self._handle_command(text)
        return response or ""

    def shutdown(self) -> None:
        logger.info("Shutting down M.A.X…")
        self._running = False
        self.audio.stop()
        self.db.end_session(self._session_id, self._turn)
        if hasattr(self.tts, "speak_and_wait"):
            self.tts.speak_and_wait("Goodbye!")
        else:
            self.tts.speak("Goodbye!", interrupt=True)
            if hasattr(self.tts, "wait_until_done"):
                self.tts.wait_until_done(timeout=5.0)

        if hasattr(self.tts, "shutdown"):
            self.tts.shutdown()
        else:
            self.tts.stop()
        logger.info("M.A.X shutdown complete.")

    # ── Internal pipeline ─────────────────────────────────────────────────────

    def _handle_command(self, raw_text: str) -> Optional[str]:
        """
        Full pipeline for one voice/text input.
        Returns the final spoken response.
        """
        if not raw_text or not raw_text.strip():
            return self._speak_and_log_direct(
                user_input=raw_text or "",
                action="conversation",
                query="none",
                final_tts="I didn't catch that. Please say that again.",
            )

        logger.info("Input: %r", raw_text)

        control = self.safety.classify_control_text(raw_text)
        if control:
            return self._handle_safety_control(raw_text, control)

        # Split compound commands
        commands = split_commands(raw_text)
        commands = self._merge_media_open_play(commands)
        last_response = None
        media_hint: Optional[str] = None

        for cmd in commands:
            last_response = self._process_single(cmd, media_hint=media_hint)
            media_hint = (
                self._last_processed_action
                if self._last_processed_action in {"youtube", "spotify"}
                else None
            )

        return last_response

    def _handle_safety_control(self, raw_text: str, control: str) -> str:
        pending = self.safety.get_pending()
        if not pending:
            return self._speak_and_log_direct(
                user_input=raw_text,
                action="conversation",
                query="none",
                final_tts="There is nothing pending to confirm right now.",
            )

        if control == "cancel":
            summary = pending.summary
            self.safety.clear()
            return self._speak_and_log_direct(
                user_input=raw_text,
                action="conversation",
                query="none",
                final_tts=f"Cancelled pending action: {summary}",
            )

        # control == "confirm"
        self.safety.clear()
        return self._execute_pending(raw_text=raw_text, pending=pending)

    def _execute_pending(self, raw_text: str, pending: PendingAction) -> str:
        override = dispatch(pending.action, pending.query, self.db, self.tts)
        final_tts = override if override else f"Completed: {pending.summary}"
        return self._speak_and_log_direct(
            user_input=raw_text,
            action=pending.action,
            query=pending.query,
            final_tts=final_tts,
        )

    def _speak_and_log_direct(self, user_input: str, action: str, query: str, final_tts: str) -> str:
        self._turn += 1
        if final_tts:
            self.tts.speak(final_tts)

        self.db.log_turn(
            session_id=self._session_id,
            turn_index=self._turn,
            user_input=user_input,
            action=action,
            query=query,
            tts_response=final_tts,
        )
        logger.info(
            "Turn %d | action=%s query=%r | said=%r",
            self._turn, action, query, (final_tts or "")[:60]
        )
        return final_tts

    def _process_single(self, text: str, media_hint: Optional[str] = None) -> str:
        """Route and execute one atomic command."""
        # Fetch context (memory + recent history)
        context = self.db.build_context_string()

        # Route via LLM
        result = self.router.route(text, context)
        result = self._apply_media_followup_hint(text, result, media_hint)

        # Planner layer: draft email payload before execution.
        if result.action == "email_send":
            plan = self.planner.prepare_email_send(user_text=text, context=context)
            if not plan.ready:
                self._last_processed_action = "email_send"
                return self._speak_and_log_direct(
                    user_input=text,
                    action="email_send",
                    query=result.query,
                    final_tts=plan.response,
                )

            self.safety.set_pending(
                action="email_send",
                query=plan.payload_json,
                summary=plan.summary,
            )
            self._last_processed_action = "email_send"
            return self._speak_and_log_direct(
                user_input=text,
                action="email_send",
                query=plan.payload_json,
                final_tts=plan.response,
            )

        # Safety gate for other risky actions.
        if self.safety.needs_approval(result.action):
            summary = f"{result.action} with query '{result.query}'"
            self.safety.set_pending(
                action=result.action,
                query=result.query,
                summary=summary,
            )
            self._last_processed_action = result.action
            return self._speak_and_log_direct(
                user_input=text,
                action=result.action,
                query=result.query,
                final_tts=(
                    f"I am ready to {summary}. Say confirm to continue or cancel to abort."
                ),
            )

        # Execute handler — may return an override TTS string
        override = dispatch(result.action, result.query, self.db, self.tts)

        # Determine final spoken text
        final_tts = override if override else result.tts_response

        self._last_processed_action = result.action
        return self._speak_and_log_direct(
            user_input=text,
            action=result.action,
            query=result.query,
            final_tts=final_tts,
        )

    @staticmethod
    def _is_media_followup_text(text: str) -> bool:
        lowered = text.lower().strip()
        if lowered.startswith(("play ", "search ", "find ")):
            return True
        tokens = set(re.findall(r"[a-z0-9']+", lowered))
        media_words = {"song", "songs", "music", "playlist", "track", "tracks", "mix", "video", "videos"}
        return bool(tokens & media_words)

    @staticmethod
    def _extract_media_query(text: str) -> str:
        cleaned = text.strip()
        lowered = cleaned.lower()
        for prefix in ("play ", "search ", "find "):
            if lowered.startswith(prefix):
                candidate = cleaned[len(prefix):].strip()
                candidate = re.sub(
                    r"^(?:for|about|on)\s+",
                    "",
                    candidate,
                    flags=re.IGNORECASE,
                ).strip()
                if candidate:
                    return candidate
        return cleaned

    @staticmethod
    def _detect_explicit_media_target(text: str) -> Optional[str]:
        lowered = text.lower()
        if re.search(r"\bspotify\b", lowered):
            return "spotify"
        if re.search(r"\b(?:youtube|you\s*tube|you\s*too|u\s*tube|yt)\b", lowered):
            return "youtube"
        return None

    @staticmethod
    def _open_media_target(text: str) -> Optional[str]:
        lowered = text.lower().strip()
        if not lowered.startswith(("open ", "launch ")):
            return None
        return MAXAssistant._detect_explicit_media_target(lowered)

    @staticmethod
    def _strip_target_from_query(query: str, target: str) -> str:
        cleaned = query.strip()
        if not cleaned:
            return cleaned

        if target == "youtube":
            pattern = r"\s+(?:on|in)\s+(?:youtube|you\s*tube|you\s*too|u\s*tube|yt)\b.*$"
        else:
            pattern = r"\s+(?:on|in)\s+spotify\b.*$"

        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip(" .,!?")
        return cleaned

    @staticmethod
    def _merge_media_open_play(commands: list[str]) -> list[str]:
        # Preserve explicit multi-step lists (3+ commands) as-is.
        if len(commands) > 2:
            return [c.strip() for c in commands if c.strip()]

        merged: list[str] = []
        i = 0
        while i < len(commands):
            current = commands[i].strip()
            target = MAXAssistant._open_media_target(current)
            if target and i + 1 < len(commands):
                nxt = commands[i + 1].strip()
                explicit_next_target = MAXAssistant._detect_explicit_media_target(nxt)
                if explicit_next_target and explicit_next_target != target:
                    merged.append(current)
                    i += 1
                    continue

                if MAXAssistant._is_media_followup_text(nxt):
                    query = MAXAssistant._extract_media_query(nxt)
                    query = MAXAssistant._strip_target_from_query(query, target)
                    if query:
                        merged_cmd = f"play {query} on {target}"
                        logger.info(
                            "Merged media open+play: %r + %r -> %r",
                            current, nxt, merged_cmd,
                        )
                        merged.append(merged_cmd)
                        i += 2
                        continue

            merged.append(current)
            i += 1

        return merged

    def _apply_media_followup_hint(self, text: str, result, media_hint: Optional[str]):
        explicit_target = self._detect_explicit_media_target(text)
        if explicit_target and self._is_media_followup_text(text):
            if result.action == explicit_target:
                if result.query:
                    result.query = self._strip_target_from_query(result.query, explicit_target)
                return result

            query = self._extract_media_query(text)
            query = self._strip_target_from_query(query, explicit_target)
            logger.info(
                "Explicit media target override: action=%s -> %s | text=%r",
                result.action,
                explicit_target,
                text,
            )
            result.action = explicit_target
            result.query = query if query else (result.query or "none")
            if explicit_target == "youtube":
                result.tts_response = f"Playing {result.query} on YouTube."
            else:
                result.tts_response = f"Playing {result.query} on Spotify."
            return result

        if media_hint not in {"youtube", "spotify"}:
            return result

        if not self._is_media_followup_text(text):
            return result

        if result.action == media_hint:
            result.query = self._strip_target_from_query(result.query or "", media_hint) or result.query
            return result

        query = self._extract_media_query(text)
        query = self._strip_target_from_query(query, media_hint)
        logger.info(
            "Media follow-up override: action=%s -> %s | text=%r",
            result.action,
            media_hint,
            text,
        )
        result.action = media_hint
        result.query = query if query else (result.query or "none")
        if media_hint == "youtube":
            result.tts_response = f"Playing {result.query} on YouTube."
        else:
            result.tts_response = f"Playing {result.query} on Spotify."
        return result


# ══════════════════════════════════════════════════════════════════════════════
# Health check
# ══════════════════════════════════════════════════════════════════════════════

def run_health_check() -> None:
    from config import DB_PATH
    import shutil

    print("\n-- M.A.X v4 Health Check ----------------------")

    # Ollama
    router = LLMRouter()
    ollama_ok = router.is_online()
    print(f"  Ollama ({CONFIG.ollama.base_url}): {'OK Online' if ollama_ok else 'FAIL Offline'}")

    # DB
    db = LocalDB()
    print(f"  SQLite DB ({DB_PATH}):  OK Accessible")

    # Whisper deps
    for pkg in ("faster_whisper", "sounddevice", "webrtcvad"):
        try:
            __import__(pkg.replace("-", "_"))
            print(f"  {pkg}: OK Installed")
        except ImportError:
            print(f"  {pkg}: FAIL MISSING")

    # TTS deps
    for pkg in ("edge_tts", "pyttsx3"):
        try:
            __import__(pkg)
            print(f"  {pkg}: OK Installed")
        except ImportError:
            print(f"  {pkg}: FAIL MISSING")

    print("-----------------------------------------------\n")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M.A.X v4 Voice Assistant")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--text", "-t",
        metavar="COMMAND",
        help="Run a single text command and exit (no microphone required).",
    )
    group.add_argument(
        "--check", "-c",
        action="store_true",
        help="Run a health check and exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.check:
        run_health_check()
        sys.exit(0)

    assistant = MAXAssistant()

    # Handle Ctrl-C gracefully
    def _sig_handler(sig, frame):
        print("\n[Ctrl-C] Shutting down…")
        assistant.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    if args.text:
        # Single-shot text mode
        response = assistant.run_text(args.text)
        print(f"MAX: {response}")
        assistant.shutdown()
    else:
        # Full voice mode
        assistant.start_voice()


if __name__ == "__main__":
    main()
