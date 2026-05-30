# ==============================================================
# tts.py — M.A.X v3.0  |  Text-to-Speech Engine
# ==============================================================
# Architecture:
#   - Non-blocking: TTS runs on a dedicated background thread.
#   - Queue-driven: Main thread pushes text; TTS thread consumes.
#   - Interruptible: A new high-priority item cancels mid-playback.
#   - Edge-TTS backend: Microsoft Neural voices, no API key needed.
#   - Pygame mixer: Low-latency MP3 playback with clean unload.
#
# Public API (all thread-safe):
#   tts = TTSEngine()
#   tts.speak("Hello, I'm MAX.")          # queue a normal utterance
#   tts.speak("STOP!", interrupt=True)    # cancel current + speak
#   tts.stop()                            # stop playback, drain queue
#   tts.shutdown()                        # full cleanup on exit
# ==============================================================

from __future__ import annotations

import asyncio
import logging
import os
import queue
import re
import tempfile
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any, Optional

import edge_tts
import pygame
try:
    import pyttsx3
except ImportError:  # pragma: no cover - optional dependency
    pyttsx3 = None

# ── Logging ───────────────────────────────────────────────────
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# Configuration dataclass
# ──────────────────────────────────────────────────────────────
@dataclass
class TTSConfig:
    """
    All tunable parameters for the TTS engine.
    Override any field at construction time:
        cfg = TTSConfig(voice="en-GB-RyanNeural", rate="+15%")
    """

    # Voice selection — full list: `edge-tts --list-voices`
    voice: str = "en-US-GuyNeural"

    # Prosody adjustments (edge-tts SSML format)
    rate: str = "+8%"        # speech rate  (-50% … +100%)
    pitch: str = "-5Hz"      # pitch offset (-200Hz … +200Hz)
    volume: str = "+0%"      # output volume (-50% … +50%)

    # File management
    tmp_dir: Optional[Path] = None   # None → system temp dir
    tmp_prefix: str = "max_tts_"

    # Playback
    pygame_frequency: int = 44100
    pygame_size: int = -16
    pygame_channels: int = 1
    pygame_buffer: int = 512

    # Queue & timing
    queue_maxsize: int = 12          # max pending utterances
    playback_poll_ms: int = 50       # how often to check get_busy()
    post_speak_delay: float = 0.15   # silence gap after each clip

    # Minimum text length to attempt TTS (avoids 1-char clips)
    min_text_length: int = 2

    # Offline fallback voice speed (used by pyttsx3)
    fallback_rate: int = 175


# ──────────────────────────────────────────────────────────────
# Internal sentinel types
# ──────────────────────────────────────────────────────────────
class _SentinelType(Enum):
    INTERRUPT = auto()   # drain queue, stop current playback
    SHUTDOWN  = auto()   # full teardown, exit worker thread


@dataclass
class _TTSItem:
    """A unit of work placed on the internal queue."""
    text: str
    priority: int = 0    # reserved for future priority lanes
    item_id: int = field(default_factory=lambda: int(time.monotonic() * 1e6))


# ──────────────────────────────────────────────────────────────
# Text sanitisation helpers
# ──────────────────────────────────────────────────────────────
# Emoji ranges (covers most Unicode emoji blocks)
_RE_EMOJI = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002500-\U00002BEF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\U0001f926-\U0001f937"
    "\U00010000-\U0010ffff"
    "\u2640-\u2642"
    "\u2600-\u2B55"
    "\u200d"
    "\u23cf"
    "\u23e9"
    "\u231a"
    "\ufe0f"
    "\u3030"
    "]+",
    flags=re.UNICODE,
)

# Smart quotes / em-dashes → ASCII equivalents TTS handles well
_UNICODE_REPLACEMENTS: dict[str, str] = {
    "\u2019": "'",   # right single quotation mark
    "\u2018": "'",   # left  single quotation mark
    "\u201c": '"',   # left  double quotation mark
    "\u201d": '"',   # right double quotation mark
    "\u2014": " — ", # em dash
    "\u2013": "-",   # en dash
    "\u2026": "...", # ellipsis
    "\u00b7": ".",   # middle dot
    "\u2022": "",    # bullet (drop it)
}

# Markdown-style syntax that sounds terrible when read aloud
_RE_MARKDOWN = re.compile(
    r"(\*{1,3}|_{1,3}|`{1,3}|~~|#{1,6}\s?|>\s?|\[|\]|\(|\))"
)


def sanitise_for_tts(text: str) -> str:
    """
    Pipeline:
      1. Unicode normalise to NFC.
      2. Replace known Unicode punctuation with ASCII equivalents.
      3. Strip emoji.
      4. Strip Markdown syntax tokens.
      5. Collapse multiple whitespace.
      6. Strip leading/trailing whitespace.
    Returns empty string if nothing remains after sanitisation.
    """
    if not text:
        return ""

    # 1. NFC normalise
    text = unicodedata.normalize("NFC", text)

    # 2. Replace known unicode symbols
    for char, replacement in _UNICODE_REPLACEMENTS.items():
        text = text.replace(char, replacement)

    # 3. Remove emoji
    text = _RE_EMOJI.sub("", text)

    # 4. Strip leftover non-ASCII (printable ASCII only)
    text = text.encode("ascii", errors="ignore").decode("ascii")

    # 5. Strip Markdown tokens
    text = _RE_MARKDOWN.sub("", text)

    # 6. Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ──────────────────────────────────────────────────────────────
# Core TTS Engine
# ──────────────────────────────────────────────────────────────
class TTSEngine:
    """
    Non-blocking, queue-driven, interruptible TTS engine.

    Usage
    -----
    engine = TTSEngine()                      # starts background thread
    engine.speak("Hello!")                    # fire-and-forget
    engine.speak("Actually, stop.", interrupt=True)
    engine.shutdown()                         # call on program exit
    """

    def __init__(self, config: Optional[TTSConfig] = None) -> None:
        self._cfg = config or TTSConfig()
        self._queue: queue.Queue = queue.Queue(maxsize=self._cfg.queue_maxsize)
        self._stop_event   = threading.Event()   # signals worker to stop playback
        self._active_lock  = threading.Lock()    # guards _is_speaking flag
        self._is_speaking  = False
        self._worker_thread: Optional[threading.Thread] = None
        self._async_loop: Optional[asyncio.AbstractEventLoop] = None

        # Temp dir for audio files
        self._tmp_dir = self._cfg.tmp_dir or Path(tempfile.gettempdir())
        self._tmp_dir.mkdir(parents=True, exist_ok=True)
        self._current_tmp_file: Optional[Path] = None
        self._offline_engine: Optional[Any] = None
        self._offline_unavailable_logged = False
        self._offline_disabled = pyttsx3 is None

        self._init_pygame()
        self._start_worker()
        log.info("[TTS] Engine initialised — voice: %s", self._cfg.voice)

    # ── Public API ────────────────────────────────────────────

    def speak(self, text: str, *, interrupt: bool = False) -> None:
        """
        Queue text for TTS playback.

        Parameters
        ----------
        text      : The string to speak. Will be sanitised automatically.
        interrupt : If True, cancel current playback and drain the queue
                    before inserting this item at the front.
        """
        clean = sanitise_for_tts(text)
        if len(clean) < self._cfg.min_text_length:
            log.debug("[TTS] speak() — text too short after sanitise, skipping.")
            return

        if interrupt:
            self._drain_and_interrupt()

        item = _TTSItem(text=clean)
        try:
            self._queue.put_nowait(item)
            log.debug("[TTS] Queued (id=%d): %.60s…", item.item_id, clean)
        except queue.Full:
            log.warning("[TTS] Queue full — dropping utterance: %.60s…", clean)

    def stop(self) -> None:
        """Stop current playback and drain the pending queue."""
        self._drain_and_interrupt()
        log.info("[TTS] stop() called — playback halted, queue drained.")

    @property
    def is_speaking(self) -> bool:
        """True while the TTS worker is actively playing audio."""
        with self._active_lock:
            return self._is_speaking

    def wait_until_done(self, timeout: float = 30.0) -> bool:
        """
        Block the caller until the TTS queue is empty and playback has
        finished.  Returns True on clean completion, False on timeout.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._queue.empty() and not self.is_speaking:
                return True
            time.sleep(self._cfg.playback_poll_ms / 1000)
        return False

    def shutdown(self) -> None:
        """
        Gracefully shut down the TTS engine.
        Call this once on program exit (e.g., in an atexit handler).
        """
        log.info("[TTS] Shutdown requested.")
        self._drain_and_interrupt()
        try:
            self._queue.put_nowait(_SentinelType.SHUTDOWN)
        except queue.Full:
            pass
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=5.0)
        self._shutdown_offline_engine()
        self._cleanup_pygame()
        log.info("[TTS] Engine shut down cleanly.")

    # ── Initialisation helpers ────────────────────────────────

    def _init_pygame(self) -> None:
        """Initialise pygame mixer with configured audio parameters."""
        try:
            if not pygame.get_init():
                pygame.init()
            pygame.mixer.init(
                frequency=self._cfg.pygame_frequency,
                size=self._cfg.pygame_size,
                channels=self._cfg.pygame_channels,
                buffer=self._cfg.pygame_buffer,
            )
            log.debug("[TTS] pygame mixer initialised.")
        except Exception as exc:
            log.error("[TTS] pygame init failed: %s", exc)
            raise RuntimeError(f"TTS pygame init failed: {exc}") from exc

    def _cleanup_pygame(self) -> None:
        try:
            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
                pygame.mixer.quit()
            if pygame.get_init():
                pygame.quit()
        except Exception as exc:
            log.debug("[TTS] pygame cleanup error (non-fatal): %s", exc)

    def _start_worker(self) -> None:
        """Spawn the background TTS worker thread."""
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="TTS-Worker",
            daemon=True,
        )
        self._worker_thread.start()
        log.debug("[TTS] Worker thread started.")

    # ── Internal worker ───────────────────────────────────────

    def _worker_loop(self) -> None:
        """
        Main loop running on the dedicated TTS thread.
        Blocks on queue.get() until an item or sentinel arrives.
        """
        # Each worker thread gets its own asyncio event loop for edge-tts
        self._async_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._async_loop)

        log.debug("[TTS] Worker loop running.")
        while True:
            try:
                item = self._queue.get(block=True, timeout=1.0)
            except queue.Empty:
                continue

            # ── Sentinel: SHUTDOWN ─────────────────────────
            if item is _SentinelType.SHUTDOWN:
                log.debug("[TTS] Received SHUTDOWN sentinel.")
                break

            # ── Sentinel: INTERRUPT (drain signal) ────────
            if item is _SentinelType.INTERRUPT:
                log.debug("[TTS] Received INTERRUPT sentinel — draining queue.")
                self._flush_queue()
                continue

            # ── Real TTS item ──────────────────────────────
            if isinstance(item, _TTSItem):
                self._process_item(item)

        # Clean up the asyncio loop
        try:
            pending = asyncio.all_tasks(self._async_loop)
            for task in pending:
                task.cancel()
            self._async_loop.run_until_complete(
                asyncio.gather(*pending, return_exceptions=True)
            )
        except Exception:
            pass
        finally:
            self._async_loop.close()
        log.debug("[TTS] Worker loop exited.")

    def _process_item(self, item: _TTSItem) -> None:
        """
        Full pipeline for one TTS item:
          1. Generate MP3 via edge-tts (async, on worker thread's loop).
          2. Load into pygame.
          3. Play and poll until done or stop_event is set.
          4. Unload and clean up temp file.
        """
        tmp_path = self._tmp_dir / f"{self._cfg.tmp_prefix}{item.item_id}.mp3"
        self._current_tmp_file = tmp_path

        try:
            # Step 1 — Generate audio
            with self._active_lock:
                self._is_speaking = True

            log.debug("[TTS] Generating audio for id=%d: %.60s…", item.item_id, item.text)
            self._stop_event.clear()

            success = self._async_loop.run_until_complete(
                self._generate_audio(item.text, tmp_path)
            )
            if not success:
                self._speak_offline(item.text)
                return

            # Verify file is non-empty
            if not tmp_path.exists() or tmp_path.stat().st_size < 100:
                log.error("[TTS] Generated file missing or too small: %s", tmp_path)
                return

            # Step 2 & 3 — Load and play
            self._play_audio(tmp_path)

        except Exception as exc:
            log.error("[TTS] process_item error (id=%d): %s", item.item_id, exc)
        finally:
            # Step 4 — Always clean up
            with self._active_lock:
                self._is_speaking = False
            self._unload_and_delete(tmp_path)
            self._current_tmp_file = None
            time.sleep(self._cfg.post_speak_delay)

    async def _generate_audio(self, text: str, output_path: Path) -> bool:
        """
        Async edge-tts generation. Runs on the worker thread's event loop.
        Returns True on success.
        """
        try:
            communicate = edge_tts.Communicate(
                text=text,
                voice=self._cfg.voice,
                rate=self._cfg.rate,
                pitch=self._cfg.pitch,
                volume=self._cfg.volume,
            )
            await communicate.save(str(output_path))
            log.debug("[TTS] Audio generated: %s (%.1f KB)",
                      output_path.name,
                      output_path.stat().st_size / 1024 if output_path.exists() else 0)
            return True
        except edge_tts.exceptions.NoAudioReceived:
            log.error("[TTS] edge-tts returned no audio for: %.60s…", text)
            return False
        except Exception as exc:
            log.error("[TTS] edge-tts generation error: %s", exc)
            return False

    def _get_offline_engine(self) -> Optional[Any]:
        if self._offline_disabled:
            if not self._offline_unavailable_logged:
                if pyttsx3 is None:
                    log.warning("[TTS] pyttsx3 not installed; offline fallback disabled.")
                else:
                    log.warning("[TTS] pyttsx3 fallback disabled after init failure.")
                self._offline_unavailable_logged = True
            return None

        if self._offline_engine is not None:
            return self._offline_engine

        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", self._cfg.fallback_rate)
            self._offline_engine = engine
            log.info("[TTS] Offline fallback enabled via pyttsx3.")
            return engine
        except Exception as exc:
            log.error("[TTS] pyttsx3 init failed: %s", exc)
            self._offline_disabled = True
            return None

    def _speak_offline(self, text: str) -> bool:
        engine = self._get_offline_engine()
        if engine is None:
            return False

        if self._stop_event.is_set():
            return False

        try:
            engine.say(text)
            engine.runAndWait()
            return True
        except Exception as exc:
            log.error("[TTS] pyttsx3 fallback playback error: %s", exc)
            return False

    def _shutdown_offline_engine(self) -> None:
        if self._offline_engine is None:
            return
        try:
            self._offline_engine.stop()
        except Exception:
            pass
        self._offline_engine = None

    def _play_audio(self, audio_path: Path) -> None:
        """
        Load the MP3 into pygame.mixer.music and poll until complete
        or until _stop_event is set (triggered by speak(interrupt=True)).
        """
        try:
            pygame.mixer.music.load(str(audio_path))
            pygame.mixer.music.play()
            log.debug("[TTS] Playback started: %s", audio_path.name)

            poll_interval = self._cfg.playback_poll_ms / 1000.0
            while pygame.mixer.music.get_busy():
                if self._stop_event.is_set():
                    pygame.mixer.music.stop()
                    log.debug("[TTS] Playback interrupted.")
                    break
                pygame.time.Clock().tick(int(1000 / self._cfg.playback_poll_ms))
                time.sleep(poll_interval)

        except pygame.error as exc:
            log.error("[TTS] pygame playback error: %s", exc)

    def _unload_and_delete(self, path: Path) -> None:
        """Unload the mixer and remove the temp file."""
        try:
            pygame.mixer.music.unload()
        except Exception:
            pass

        # Retry loop — Windows sometimes holds the file handle briefly
        for attempt in range(8):
            try:
                if path.exists():
                    path.unlink()
                return
            except PermissionError:
                time.sleep(0.08)
        log.warning("[TTS] Could not delete temp file after retries: %s", path)

    # ── Interrupt helpers ─────────────────────────────────────

    def _drain_and_interrupt(self) -> None:
        """
        Signal the worker to stop mid-playback, then flush the queue.
        Thread-safe: can be called from any thread.
        """
        self._stop_event.set()
        # Stop pygame immediately from this thread too (safe cross-thread)
        try:
            if pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                pygame.mixer.music.stop()
        except Exception:
            pass
        if self._offline_engine is not None:
            try:
                self._offline_engine.stop()
            except Exception:
                pass
        # Push an INTERRUPT sentinel so the worker knows to flush remaining items
        try:
            self._queue.put_nowait(_SentinelType.INTERRUPT)
        except queue.Full:
            pass

    def _flush_queue(self) -> None:
        """Empty the queue without processing any items."""
        flushed = 0
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                flushed += 1
            except queue.Empty:
                break
        if flushed:
            log.debug("[TTS] Flushed %d pending item(s) from queue.", flushed)


# ──────────────────────────────────────────────────────────────
# Available voices helper
# ──────────────────────────────────────────────────────────────
async def _fetch_voices_async() -> list[dict]:
    return await edge_tts.list_voices()


def get_available_voices(filter_locale: Optional[str] = None) -> list[dict]:
    """
    Return a list of all edge-tts voices, optionally filtered by locale.

    Parameters
    ----------
    filter_locale : e.g. "en-US", "en-IN", "hi-IN"

    Returns
    -------
    List of dicts with keys: Name, ShortName, Gender, Locale, etc.

    Example
    -------
    voices = get_available_voices(filter_locale="en-US")
    for v in voices:
        print(v["ShortName"], v["Gender"])
    """
    try:
        loop = asyncio.new_event_loop()
        voices: list[dict] = loop.run_until_complete(_fetch_voices_async())
        loop.close()
        if filter_locale:
            voices = [v for v in voices if v.get("Locale", "").startswith(filter_locale)]
        return voices
    except Exception as exc:
        log.error("[TTS] Could not fetch voice list: %s", exc)
        return []


# ──────────────────────────────────────────────────────────────
# Module-level singleton factory
# ──────────────────────────────────────────────────────────────
_global_engine: Optional[TTSEngine] = None
_engine_lock = threading.Lock()


def get_engine(config: Optional[TTSConfig] = None) -> TTSEngine:
    """
    Return the module-level singleton TTSEngine, creating it on first call.
    Use this instead of constructing TTSEngine directly unless you need
    multiple independent engines.

    Example
    -------
    from tts import get_engine
    tts = get_engine()
    tts.speak("MAX is online.")
    """
    global _global_engine
    with _engine_lock:
        if _global_engine is None:
            _global_engine = TTSEngine(config)
    return _global_engine


def shutdown_engine() -> None:
    """Shut down the global singleton. Call once on program exit."""
    global _global_engine
    with _engine_lock:
        if _global_engine is not None:
            _global_engine.shutdown()
            _global_engine = None


# ──────────────────────────────────────────────────────────────
# Quick self-test  (python tts.py)
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import atexit

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s  %(levelname)-7s  %(name)s — %(message)s",
    )

    cfg = TTSConfig(voice="en-US-GuyNeural", rate="+8%", pitch="-5Hz")
    engine = TTSEngine(cfg)
    atexit.register(engine.shutdown)

    print("\n[TEST 1] Basic speak")
    engine.speak("Hey, M.A.X is online. All systems operational.")
    engine.wait_until_done()

    print("\n[TEST 2] Queue multiple utterances")
    engine.speak("First utterance in the queue.")
    engine.speak("Second utterance right behind it.")
    engine.speak("Third one. The queue should handle all of these cleanly.")
    engine.wait_until_done()

    print("\n[TEST 3] Interrupt mid-sentence")
    engine.speak("This is a very long sentence that will be interrupted before it can finish speaking completely.")
    time.sleep(1.2)
    engine.speak("Interrupted! New message takes over.", interrupt=True)
    engine.wait_until_done()

    print("\n[TEST 4] Sanitisation (emoji + markdown + unicode)")
    engine.speak("Hey! 🔥 **Bold** and `code` and a smart quote here\u2019s one.")
    engine.wait_until_done()

    print("\n[TEST 5] Empty / too-short string (should be silently dropped)")
    engine.speak("")
    engine.speak("x")
    engine.wait_until_done()

    print("\nAll tests complete.")
    engine.shutdown()
