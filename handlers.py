"""
M.A.X v4 — Action Handlers

Each handler is a callable that receives:
    query : str           — the extracted parameter from the LLM
    db    : LocalDB       — for memory read/write
    tts   : TTSEngine     — to speak intermediate feedback

Returns a str: the final TTS confirmation (or empty string to reuse
the tts_response from the LLM).

Register new handlers in HANDLER_REGISTRY at the bottom of this file.
"""

from __future__ import annotations

import ast
import json
import logging
import math
import operator
import os
import platform
import re
import subprocess
import threading
import time
import webbrowser
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Optional
from urllib.parse import quote, quote_plus, urlencode

import requests

from connectors import GoogleCalendarConnector, GmailAPIConnector, LocalNotesConnector
from config import CONFIG
from local_db import LocalDB
from process_tracking import ActiveProcessRegistry
from tts import TTSEngine

try:
    import psutil  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    psutil = None

logger = logging.getLogger("max.handlers")

# ── Type alias ────────────────────────────────────────────────────────────────
HandlerFn = Callable[[str, LocalDB, TTSEngine], str]

# ── Platform helpers ──────────────────────────────────────────────────────────
_SYSTEM = platform.system()  # "Windows" | "Darwin" | "Linux"

# Connector singletons (stateless wrappers).
_GMAIL_CONNECTOR = GmailAPIConnector()
_CALENDAR_CONNECTOR = GoogleCalendarConnector()
_NOTES_CONNECTOR = LocalNotesConnector()

_PROCESS_REGISTRY = ActiveProcessRegistry()
ACTIVE_SESSIONS: dict[str, dict[str, Any]] = {}
LAST_ACTIVE_APP: Optional[str] = None

_MEDIA_APPS = {"youtube", "spotify"}
_APP_PROCESS_CANDIDATES: dict[str, list[str]] = {
    "spotify": ["spotify.exe", "spotify"],
    "notepad": ["notepad.exe", "notepad"],
    "telegram": ["telegram.exe", "telegram-desktop", "telegram"],
    "whatsapp": ["whatsapp.exe", "whatsapp"],
    "chrome": ["chrome.exe", "google-chrome", "chrome"],
    "brave": ["brave.exe", "brave-browser", "brave"],
    "edge": ["msedge.exe", "microsoft-edge", "edge"],
}
_APP_ALIASES: dict[str, tuple[str, ...]] = {
    "youtube": ("youtube", "you tube", "you too", "yt", "u tube"),
    "spotify": ("spotify",),
    "chrome": ("chrome", "google chrome"),
    "brave": ("brave",),
    "edge": ("edge", "microsoft edge"),
    "telegram": ("telegram",),
    "whatsapp": ("whatsapp", "whats app"),
    "gmail": ("gmail", "email app"),
    "notepad": ("notepad", "note pad", "text editor"),
}
_GENERIC_MEDIA_WORDS = {"music", "song", "songs", "playlist", "playback", "video", "videos"}
_GENERIC_REFERENTS = {"it", "that", "this", "app", "application"}
_CLOSE_COMMAND_RE = re.compile(
    r"^\s*(?:close|exit|quit|terminate|shut(?:\s+down)?)\b",
    flags=re.IGNORECASE,
)
_STOP_COMMAND_RE = re.compile(
    r"^\s*(?:stop|pause|turn\s+off|end)\b",
    flags=re.IGNORECASE,
)


def _sync_tracking_cache() -> None:
    global LAST_ACTIVE_APP
    snapshot = _PROCESS_REGISTRY.snapshot()
    ACTIVE_SESSIONS.clear()
    ACTIVE_SESSIONS.update(snapshot)
    LAST_ACTIVE_APP = _PROCESS_REGISTRY.last_active_app()


def _normalise_app_name(raw: str) -> str:
    text = (raw or "").strip().lower()
    if not text:
        return ""

    for canonical, aliases in _APP_ALIASES.items():
        for alias in aliases:
            pattern = r"\b" + r"\s+".join(re.escape(part) for part in alias.split()) + r"\b"
            if re.search(pattern, text, flags=re.IGNORECASE):
                return canonical

    return text.replace(" ", "_")


def _candidate_process_names(app_name: str, process_name: str = "") -> list[str]:
    names: list[str] = []
    if process_name:
        names.append(process_name)
    names.extend(_APP_PROCESS_CANDIDATES.get(app_name, []))

    deduped: list[str] = []
    seen: set[str] = set()
    for name in names:
        key = name.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(name.strip())
    return deduped


def _resolve_browser_context() -> str:
    if LAST_ACTIVE_APP in {"chrome", "brave", "edge"}:
        return LAST_ACTIVE_APP or ""
    for browser in ("chrome", "brave", "edge"):
        if browser in ACTIVE_SESSIONS:
            return browser
    return ""


def _youtube_browser_fallback_candidates(session: Any = None) -> list[str]:
    candidates: list[str] = []

    if session is not None:
        browser = str(getattr(session, "metadata", {}).get("browser", "")).strip().lower()
        if browser in {"chrome", "brave", "edge"}:
            candidates.append(browser)

    if LAST_ACTIVE_APP in {"chrome", "brave", "edge"}:
        candidates.append(LAST_ACTIVE_APP or "")

    for browser in ("chrome", "brave", "edge"):
        if browser in ACTIVE_SESSIONS:
            candidates.append(browser)

    # Last-resort broad fallback order for browser-hosted YouTube.
    candidates.extend(["chrome", "brave", "edge"])

    deduped: list[str] = []
    seen: set[str] = set()
    for name in candidates:
        key = (name or "").strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(key)
    return deduped


def _track_session(
    app_name: str,
    *,
    app_type: str,
    status: str = "running",
    process_name: str = "",
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    canonical = _normalise_app_name(app_name)
    if not canonical:
        return
    _PROCESS_REGISTRY.register(
        canonical,
        session_type=app_type,
        process_name=process_name,
        status=status,
        metadata=metadata or {},
    )
    _sync_tracking_cache()


def _update_session_status(app_name: str, status: str) -> None:
    canonical = _normalise_app_name(app_name)
    if not canonical:
        return
    _PROCESS_REGISTRY.set_status(canonical, status)
    _sync_tracking_cache()


def _remove_session(app_name: str) -> None:
    canonical = _normalise_app_name(app_name)
    if not canonical:
        return
    _PROCESS_REGISTRY.remove(canonical)
    _sync_tracking_cache()


def _ok_result(message: str, reason: str = "") -> dict[str, str]:
    payload = {"status": "success", "message": message}
    if reason:
        payload["reason"] = reason
    return payload


def _fail_result(message: str, reason: str = "") -> dict[str, str]:
    payload = {"status": "failed", "message": message}
    if reason:
        payload["reason"] = reason
    return payload


def _is_process_running(process_name: str) -> bool:
    target = (process_name or "").strip().lower()
    if not target:
        return False

    if psutil is not None:
        try:
            for proc in psutil.process_iter(["name"]):
                name = (proc.info.get("name") or "").strip().lower()
                if name == target:
                    return True
        except Exception:
            pass

    try:
        if _SYSTEM == "Windows":
            result = subprocess.run(
                ["tasklist", "/FI", f"IMAGENAME eq {process_name}"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=3,
                check=False,
            )
            output = (result.stdout or "").lower()
            return target in output

        result = subprocess.run(
            ["pgrep", "-f", process_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
            check=False,
        )
        return result.returncode == 0
    except Exception:
        return False


def _terminate_process_name(process_name: str, retries: int = 2, delay: float = 0.35) -> bool:
    target = (process_name or "").strip()
    if not target:
        return False

    had_match = _is_process_running(target)
    if not had_match:
        return False

    for _ in range(max(1, retries)):
        if psutil is not None:
            try:
                matches = []
                target_lower = target.lower()
                for proc in psutil.process_iter(["name"]):
                    name = (proc.info.get("name") or "").strip().lower()
                    if name == target_lower:
                        matches.append(proc)

                for proc in matches:
                    try:
                        proc.terminate()
                    except Exception:
                        continue

                if matches:
                    gone, alive = psutil.wait_procs(matches, timeout=1.2)
                    for proc in alive:
                        try:
                            proc.kill()
                        except Exception:
                            continue
                    if alive:
                        psutil.wait_procs(alive, timeout=1.0)
            except Exception:
                logger.debug("psutil terminate failed for %s", target, exc_info=True)

        else:
            try:
                if _SYSTEM == "Windows":
                    subprocess.run(
                        ["taskkill", "/IM", target, "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                        check=False,
                    )
                else:
                    subprocess.run(
                        ["pkill", "-f", target],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                        check=False,
                    )
            except Exception:
                logger.debug("subprocess terminate failed for %s", target, exc_info=True)

        time.sleep(delay)
        if not _is_process_running(target):
            return True

    return not _is_process_running(target)


def _try_media_pause_hotkey() -> bool:
    return _spotify_keystroke("pause")


def _extract_control_target(text: str) -> str:
    lowered = (text or "").strip().lower()
    if not lowered:
        return ""

    for app, aliases in _APP_ALIASES.items():
        for alias in aliases:
            pattern = r"\b" + r"\s+".join(re.escape(part) for part in alias.split()) + r"\b"
            if re.search(pattern, lowered, flags=re.IGNORECASE):
                return app

    if any(re.search(rf"\b{re.escape(word)}\b", lowered) for word in _GENERIC_MEDIA_WORDS):
        if LAST_ACTIVE_APP in _MEDIA_APPS:
            return LAST_ACTIVE_APP or ""
        if "spotify" in ACTIVE_SESSIONS:
            return "spotify"
        if "youtube" in ACTIVE_SESSIONS:
            return "youtube"

    if any(re.search(rf"\b{re.escape(word)}\b", lowered) for word in _GENERIC_REFERENTS):
        return LAST_ACTIVE_APP or ""

    return ""


def close_app(app_name: str) -> dict[str, str]:
    canonical = _normalise_app_name(app_name)
    if not canonical:
        return _fail_result("Please tell me which app you want to close.", reason="missing_target")

    session = _PROCESS_REGISTRY.get(canonical)
    process_candidates = _candidate_process_names(
        canonical,
        session.process_name if session else "",
    )

    if canonical == "youtube":
        stop_result = stop_media("youtube")
        if stop_result["status"] == "success":
            _remove_session("youtube")
            return _ok_result("Stopped YouTube playback.", reason="media_pause")

    if canonical == "gmail":
        browser = ""
        if session:
            browser = str(session.metadata.get("browser", "")).strip().lower()
        if browser in {"chrome", "brave", "edge"}:
            browser_result = close_app(browser)
            if browser_result["status"] == "success":
                _remove_session("gmail")
                return _ok_result(f"Closed {browser}, which was hosting Gmail.")

    if not session and not any(_is_process_running(name) for name in process_candidates):
        return _fail_result(f"{canonical} is not active right now.", reason="not_active")

    for name in process_candidates:
        if _terminate_process_name(name, retries=3):
            _remove_session(canonical)
            logger.info("Closed app %s via process %s", canonical, name)
            return _ok_result(f"Closed {canonical}.")

    if canonical == "youtube":
        for browser in _youtube_browser_fallback_candidates(session=session):
            browser_result = close_app(browser)
            if browser_result["status"] == "success":
                _remove_session("youtube")
                return _ok_result(
                    f"I couldn't close only the YouTube tab, so I closed {browser}.",
                    reason="browser_fallback",
                )

    return _fail_result(f"I couldn't close {canonical} right now.", reason="terminate_failed")


def stop_media(app_name: str) -> dict[str, str]:
    canonical = _normalise_app_name(app_name)
    if not canonical:
        return _fail_result("Please tell me what media to stop.", reason="missing_target")

    if canonical not in _MEDIA_APPS:
        return _fail_result(f"{canonical} is not a media app I can stop.", reason="not_media")

    if canonical == "spotify":
        paused = _try_media_pause_hotkey()
        if paused:
            _update_session_status("spotify", "paused")
            return _ok_result("Stopped Spotify playback.")
        close_result = close_app("spotify")
        if close_result["status"] == "success":
            return _ok_result(
                "I couldn't pause Spotify cleanly, so I closed the app instead.",
                reason="close_app_fallback",
            )
        return _fail_result("I couldn't pause Spotify right now.", reason="pause_failed")

    paused = _try_media_pause_hotkey()
    if paused:
        _update_session_status("youtube", "paused")
        return _ok_result("Stopped YouTube playback.")

    session = _PROCESS_REGISTRY.get("youtube")
    for browser in _youtube_browser_fallback_candidates(session=session):
        browser_result = close_app(browser)
        if browser_result["status"] == "success":
            _remove_session("youtube")
            return _ok_result(
                f"I couldn't pause playback, so I closed {browser} to stop YouTube.",
                reason="close_browser_fallback",
            )

    return _fail_result("I couldn't stop YouTube playback right now.", reason="stop_failed")


def close_last_active() -> dict[str, str]:
    last = _PROCESS_REGISTRY.last_active_app()
    if not last:
        return _fail_result("There is no active app to close right now.", reason="no_last_active")
    return close_app(last)


def _parse_close_stop_request(text: str) -> tuple[str, str]:
    request = (text or "").strip().lower()
    if not request:
        return "close", ""

    intent = "close"
    if _STOP_COMMAND_RE.search(request):
        intent = "stop"
    elif _CLOSE_COMMAND_RE.search(request):
        intent = "close"

    target = _extract_control_target(request)
    if not target and request in {"close", "stop", "exit", "quit"}:
        target = LAST_ACTIVE_APP or ""

    return intent, target


def handle_close_control(query: str, db: LocalDB, tts: TTSEngine) -> str:
    request = (query or "").strip()
    if not request:
        result = close_last_active()
        return result["message"]

    lowered = request.lower()
    if re.search(r"\b(all|everything)\b", lowered):
        return "I can close one app at a time for safety. Say: close spotify or close chrome."

    if not (_STOP_COMMAND_RE.search(lowered) or _CLOSE_COMMAND_RE.search(lowered)):
        return "Please say close or stop with an app name, for example: close spotify."

    intent, target = _parse_close_stop_request(request)
    if not target:
        if intent == "close":
            result = close_last_active()
            return result["message"]
        if LAST_ACTIVE_APP:
            target = LAST_ACTIVE_APP

    if not target:
        return "Please tell me which app you want me to close or stop."

    if intent == "stop":
        if target in _MEDIA_APPS:
            result = stop_media(target)
        else:
            result = close_app(target)
        return result["message"]

    result = close_app(target)
    return result["message"]


def _open_url(url: str) -> None:
    webbrowser.open(url)


def _run(cmd: list[str], shell: bool = False) -> None:
    try:
        subprocess.Popen(cmd, shell=shell,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError as exc:
        raise RuntimeError(f"App not found: {exc}") from exc


# ══════════════════════════════════════════════════════════════════════════════
# HANDLERS
# ══════════════════════════════════════════════════════════════════════════════

# ── YouTube ───────────────────────────────────────────────────────────────────

def _looks_like_youtube_open_intent(text: str) -> bool:
    lowered = (text or "").strip().lower()
    if not lowered:
        return True

    alias = r"(?:youtube|you\s*tube|you\s*too|u\s*tube|yt|you+t+u+b+e+)"
    if re.fullmatch(alias, lowered):
        return True
    if lowered in {"none", "open", "launch", "start"}:
        return True
    if re.fullmatch(rf"(?:open|show|launch|start|go(?:\s+to)?)\s+(?:me\s+)?{alias}", lowered):
        return True
    return False


def handle_youtube(query: str, db: LocalDB, tts: TTSEngine) -> str:
    browser_hint = _resolve_browser_context()
    browser_proc = ""
    if browser_hint:
        browser_proc = _APP_PROCESS_CANDIDATES.get(browser_hint, [""])[0]

    if _looks_like_youtube_open_intent(query):
        _open_url("https://www.youtube.com")
        _track_session(
            "youtube",
            app_type="media",
            status="running",
            process_name=browser_proc,
            metadata={"browser": browser_hint, "query": ""},
        )
        return "Opening YouTube."

    video_url, spoken_title = _resolve_youtube_video(query)
    if video_url:
        _open_url(video_url)
        _track_session(
            "youtube",
            app_type="media",
            status="playing",
            process_name=browser_proc,
            metadata={"browser": browser_hint, "query": query},
        )
        return f"Playing {spoken_title} on YouTube."

    search_url = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
    _open_url(search_url)
    _track_session(
        "youtube",
        app_type="media",
        status="searching",
        process_name=browser_proc,
        metadata={"browser": browser_hint, "query": query},
    )
    return f"Searching YouTube for {query}."


def _resolve_youtube_video(query: str) -> tuple[Optional[str], str]:
    # Primary: youtubesearchpython if available.
    try:
        from youtubesearchpython import VideosSearch  # type: ignore
        vs = VideosSearch(query, limit=1)
        results = vs.result().get("result", [])
        if results:
            video_url = str(results[0].get("link", "")).strip()
            if video_url:
                if "autoplay=" not in video_url and "watch?" in video_url:
                    sep = "&" if "?" in video_url else "?"
                    video_url = f"{video_url}{sep}autoplay=1"
                spoken = str(results[0].get("title", query)).strip() or query
                return video_url, spoken
    except Exception as exc:
        logger.debug("youtubesearchpython unavailable (%s), trying HTML fallback.", exc)

    # Fallback: parse first video id from YouTube search HTML.
    try:
        search_url = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
        resp = requests.get(
            search_url,
            timeout=6,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                )
            },
        )
        resp.raise_for_status()
        video_id = _extract_first_youtube_video_id(resp.text)
        if video_id:
            return f"https://www.youtube.com/watch?v={video_id}&autoplay=1", query
    except Exception as exc:
        logger.debug("YouTube HTML fallback failed (%s), opening search.", exc)

    return "", query


def _extract_first_youtube_video_id(html: str) -> Optional[str]:
    ids = re.findall(r'"videoId":"([A-Za-z0-9_-]{11})"', html)
    seen: set[str] = set()
    for video_id in ids:
        if video_id in seen:
            continue
        seen.add(video_id)
        return video_id
    return None


# ── Spotify ───────────────────────────────────────────────────────────────────

def handle_spotify(query: str, db: LocalDB, tts: TTSEngine) -> str:
    raw_query = (query or "").strip()
    lowered = raw_query.lower()
    spotify_proc = _APP_PROCESS_CANDIDATES.get("spotify", ["spotify.exe"])[0]

    # Control intents via spotipy (if configured) or keyboard shortcuts
    if lowered in ("pause", "stop") or re.search(r"\b(pause|stop)\b", lowered):
        _spotify_keystroke("pause")
        _update_session_status("spotify", "paused")
        return "Pausing Spotify."
    if lowered in ("play", "resume"):
        _spotify_keystroke("play")
        _track_session("spotify", app_type="media", status="playing", process_name=spotify_proc)
        return "Resuming playback."
    if lowered in ("next", "skip") or re.search(r"\b(next|skip)\b", lowered):
        _spotify_keystroke("next_track")
        _track_session("spotify", app_type="media", status="playing", process_name=spotify_proc)
        return "Skipping to next track."
    if lowered in ("previous", "back") or re.search(r"\b(previous|back|last)\b", lowered):
        _spotify_keystroke("prev_track")
        _track_session("spotify", app_type="media", status="playing", process_name=spotify_proc)
        return "Going back to previous track."

    # Open intent should open Spotify directly, not search for "none".
    if not lowered or lowered in {"none", "open", "spotify", "launch"}:
        if _open_spotify_home():
            _track_session("spotify", app_type="native_app", status="running", process_name=spotify_proc)
            return "Opening Spotify."
        _track_session("spotify", app_type="media", status="running", process_name=spotify_proc)
        return "I couldn't open Spotify app, so I opened Spotify Web."

    # "play <query>" should search <query> rather than include the verb.
    search_query = raw_query
    if lowered.startswith("play "):
        candidate = raw_query[5:].strip()
        if candidate:
            search_query = candidate

    # First try native in-app automation so playback really starts.
    if _spotify_try_native_search_play(search_query):
        _track_session(
            "spotify",
            app_type="media",
            status="playing",
            process_name=spotify_proc,
            metadata={"query": search_query},
        )
        return f"Playing {search_query} on Spotify."

    # Fallback: open Spotify search (app URI first, then web).
    if _open_spotify_search(search_query):
        _track_session(
            "spotify",
            app_type="media",
            status="searching",
            process_name=spotify_proc,
            metadata={"query": search_query},
        )
        return f"Opening Spotify search for {search_query}."

    _open_url(f"https://open.spotify.com/search/{quote(search_query)}")
    _track_session(
        "spotify",
        app_type="media",
        status="searching",
        process_name=spotify_proc,
        metadata={"query": search_query},
    )
    return f"Opening Spotify search for {search_query}."


def _open_spotify_home() -> bool:
    """
    Try local app launch first, then protocol, then web fallback.
    Returns True if app/protocol launch path was attempted successfully.
    """
    if _SYSTEM == "Windows":
        candidates = [
            r"C:\Users\{}\AppData\Roaming\Spotify\Spotify.exe".format(
                os.getenv("USERNAME", "")
            ),
            r"C:\Users\{}\AppData\Local\Microsoft\WindowsApps\Spotify.exe".format(
                os.getenv("USERNAME", "")
            ),
            r"C:\Program Files\Spotify\Spotify.exe",
        ]
        for exe in candidates:
            if os.path.exists(exe):
                try:
                    _run([exe])
                    return True
                except Exception:
                    continue
        try:
            os.startfile("spotify:")
            return True
        except Exception:
            _open_url("https://open.spotify.com")
            return False

    if _SYSTEM == "Darwin":
        try:
            _run(["open", "-a", "Spotify"])
            return True
        except Exception:
            _open_url("https://open.spotify.com")
            return False

    # Linux and others
    for cmd in (["spotify"], ["spotify-launcher"], ["xdg-open", "spotify:"]):
        try:
            _run(cmd)
            return True
        except Exception:
            continue

    _open_url("https://open.spotify.com")
    return False


def _open_spotify_search(search_query: str) -> bool:
    search_uri = f"spotify:search:{quote(search_query)}"
    try:
        if _SYSTEM == "Windows":
            os.startfile(search_uri)
        elif _SYSTEM == "Darwin":
            _run(["open", search_uri])
        else:
            _run(["xdg-open", search_uri])
        return True
    except Exception as exc:
        logger.debug("spotify search launch failed: %s", exc)
        return False


def _spotify_try_native_search_play(search_query: str) -> bool:
    if _SYSTEM != "Windows":
        return False

    if not _open_spotify_home():
        return False

    # Open search route first so playback commands operate on intended query.
    _open_spotify_search(search_query)

    if _spotify_try_windows_sendkeys_play(search_query):
        return True

    try:
        import keyboard  # type: ignore
    except Exception as exc:
        logger.debug("keyboard automation unavailable: %s", exc)
        return False

    try:
        # Fallback path: requires Spotify to already be focused.
        time.sleep(0.8)
        keyboard.press_and_release("ctrl+l")
        time.sleep(0.08)
        keyboard.press_and_release("ctrl+a")
        keyboard.press_and_release("backspace")
        keyboard.write(search_query, delay=0.01)
        keyboard.press_and_release("enter")
        time.sleep(0.8)
        keyboard.press_and_release("tab")
        time.sleep(0.08)
        keyboard.press_and_release("down")
        time.sleep(0.08)
        keyboard.press_and_release("enter")
        return True
    except Exception as exc:
        logger.debug("spotify native search/play failed: %s", exc)
        return False


def _spotify_try_windows_sendkeys_play(search_query: str) -> bool:
    sendkeys_query = _escape_windows_sendkeys(search_query).replace("'", "''")
    script = r"""
$ErrorActionPreference = 'Stop'
$wshell = New-Object -ComObject WScript.Shell
$activated = $false
for ($i = 0; $i -lt 8; $i++) {
    if ($wshell.AppActivate('Spotify')) { $activated = $true; break }
    Start-Sleep -Milliseconds 300
}
if (-not $activated) { exit 2 }
Start-Sleep -Milliseconds 250
$wshell.SendKeys('^l')
Start-Sleep -Milliseconds 80
$wshell.SendKeys('^a')
Start-Sleep -Milliseconds 60
$wshell.SendKeys('{BACKSPACE}')
Start-Sleep -Milliseconds 80
$wshell.SendKeys('__QUERY__')
Start-Sleep -Milliseconds 160
$wshell.SendKeys('{ENTER}')
Start-Sleep -Milliseconds 850
$wshell.SendKeys('{TAB}')
Start-Sleep -Milliseconds 80
$wshell.SendKeys('{DOWN}')
Start-Sleep -Milliseconds 80
$wshell.SendKeys('{ENTER}')
"""
    script = script.replace("__QUERY__", sendkeys_query)
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=12,
            check=False,
        )
        return result.returncode == 0
    except Exception as exc:
        logger.debug("spotify windows sendkeys automation failed: %s", exc)
        return False


def _escape_windows_sendkeys(text: str) -> str:
    """
    Escape characters that are special in WScript.Shell SendKeys.
    """
    mapping = {
        "{": "{{}",
        "}": "{}}",
        "+": "{+}",
        "^": "{^}",
        "%": "{%}",
        "~": "{~}",
        "(": "{(}",
        ")": "{)}",
        "[": "{[}",
        "]": "{]}",
    }
    return "".join(mapping.get(ch, ch) for ch in text)


def _spotify_keystroke(action: str) -> bool:
    try:
        import keyboard  # type: ignore
        mapping = {
            "pause": "media play/pause",
            "play":  "media play/pause",
            "next_track": "media next",
            "prev_track": "media previous",
        }
        key = mapping.get(action, "")
        if not key:
            return False
        keyboard.press_and_release(key)
        return True
    except Exception as exc:
        logger.debug("keyboard control failed: %s", exc)
        return False


# ── Telegram ──────────────────────────────────────────────────────────────────

def handle_telegram(query: str, db: LocalDB, tts: TTSEngine) -> str:
    paths = {
        "Windows": [
            r"C:\Users\{}\AppData\Roaming\Telegram Desktop\Telegram.exe".format(
                os.getenv("USERNAME", "")
            ),
            r"C:\Program Files\Telegram Desktop\Telegram.exe",
        ],
        "Darwin":  ["/Applications/Telegram.app"],
        "Linux":   ["telegram-desktop", "Telegram"],
    }
    for path in paths.get(_SYSTEM, []):
        try:
            if _SYSTEM == "Windows":
                _run([path])
            elif _SYSTEM == "Darwin":
                _run(["open", path])
            else:
                _run([path])
            _track_session(
                "telegram",
                app_type="native_app",
                status="running",
                process_name=_APP_PROCESS_CANDIDATES.get("telegram", [""])[0],
            )
            return "Opening Telegram."
        except Exception:
            continue
    _open_url("https://web.telegram.org")
    _track_session("telegram", app_type="browser", status="running")
    return "Opening Telegram Web."


# ── Browsers ──────────────────────────────────────────────────────────────────

def _open_browser(browser: str, query: str) -> str:
    executables = {
        "chrome": {
            "Windows": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "Darwin":  "open -a 'Google Chrome'",
            "Linux":   "google-chrome",
        },
        "brave": {
            "Windows": r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
            "Darwin":  "open -a 'Brave Browser'",
            "Linux":   "brave-browser",
        },
        "edge": {
            "Windows": r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            "Darwin":  "open -a 'Microsoft Edge'",
            "Linux":   "microsoft-edge",
        },
    }
    exe = executables.get(browser, {}).get(_SYSTEM, "")
    url = f"https://www.google.com/search?q={quote_plus(query)}" if query and query != "none" else ""
    process_name = _APP_PROCESS_CANDIDATES.get(browser, [""])[0]

    try:
        if _SYSTEM == "Windows":
            cmd = [exe, url] if url else [exe]
            _run(cmd)
        else:
            os.system(f"{exe} {url}")
        _track_session(
            browser,
            app_type="browser",
            status="searching" if url else "running",
            process_name=process_name,
            metadata={"query": query or "", "url": url},
        )
        label = browser.capitalize()
        return f"Opening {label}{' and searching for ' + query if url else ''}."
    except Exception:
        if url:
            _open_url(url)
        _track_session(
            browser,
            app_type="browser",
            status="searching" if url else "running",
            process_name=process_name,
            metadata={"query": query or "", "url": url},
        )
        return f"Opened {browser}."


def handle_chrome(query: str, db: LocalDB, tts: TTSEngine) -> str:
    return _open_browser("chrome", query)

def handle_brave(query: str, db: LocalDB, tts: TTSEngine) -> str:
    return _open_browser("brave", query)

def handle_edge(query: str, db: LocalDB, tts: TTSEngine) -> str:
    return _open_browser("edge", query)


# ── WhatsApp ──────────────────────────────────────────────────────────────────

def handle_whatsapp(query: str, db: LocalDB, tts: TTSEngine) -> str:
    wa_paths = {
        "Windows": r"C:\Users\{}\AppData\Local\WhatsApp\WhatsApp.exe".format(
            os.getenv("USERNAME", "")
        ),
    }
    try:
        path = wa_paths.get(_SYSTEM, "")
        if path and os.path.exists(path):
            _run([path])
            _track_session(
                "whatsapp",
                app_type="native_app",
                status="running",
                process_name=_APP_PROCESS_CANDIDATES.get("whatsapp", [""])[0],
            )
            return "Opening WhatsApp."
    except Exception:
        pass
    _open_url("https://web.whatsapp.com")
    _track_session("whatsapp", app_type="browser", status="running")
    return "Opening WhatsApp Web."


# ── Gmail ─────────────────────────────────────────────────────────────────────

def handle_gmail(query: str, db: LocalDB, tts: TTSEngine) -> str:
    lowered = query.lower().strip()
    browser_hint = _resolve_browser_context()
    process_name = ""
    if browser_hint:
        process_name = _APP_PROCESS_CANDIDATES.get(browser_hint, [""])[0]

    if not query or lowered in {"none", "open", "inbox", "check"}:
        _open_url("https://mail.google.com/mail/u/0/#inbox")
        _track_session(
            "gmail",
            app_type="browser",
            status="running",
            process_name=process_name,
            metadata={"browser": browser_hint, "query": ""},
        )
        return "Opening Gmail."

    to_addr, subject, body = _parse_gmail_compose_query(query)
    if to_addr or subject or body or any(k in lowered for k in ("compose", "draft", "send")):
        params = {}
        if to_addr:
            params["to"] = to_addr
        if subject:
            params["su"] = subject
        if body:
            params["body"] = body

        compose_url = "https://mail.google.com/mail/u/0/?view=cm&fs=1&tf=1"
        if params:
            compose_url += "&" + urlencode(params)
        _open_url(compose_url)
        _track_session(
            "gmail",
            app_type="browser",
            status="running",
            process_name=process_name,
            metadata={"browser": browser_hint, "query": query},
        )
        return "Opening Gmail compose."

    _open_url(f"https://mail.google.com/mail/u/0/#search/{quote_plus(query)}")
    _track_session(
        "gmail",
        app_type="browser",
        status="searching",
        process_name=process_name,
        metadata={"browser": browser_hint, "query": query},
    )
    return f"Searching Gmail for {query}."


def _parse_gmail_compose_query(query: str) -> tuple[str, str, str]:
    to_addr = ""
    subject = ""
    body = ""

    to_match = re.search(
        r"\bto\s+([A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,})",
        query,
        flags=re.IGNORECASE,
    )
    if to_match:
        to_addr = to_match.group(1).strip()

    subject_match = re.search(
        r"\bsubject\s+(.+?)(?=\s+\bbody\b|$)",
        query,
        flags=re.IGNORECASE,
    )
    if subject_match:
        subject = subject_match.group(1).strip(" .,:;")

    body_match = re.search(
        r"\bbody\s+(.+)$",
        query,
        flags=re.IGNORECASE,
    )
    if body_match:
        body = body_match.group(1).strip()

    return to_addr, subject, body


# ── Notepad ───────────────────────────────────────────────────────────────────

def handle_notepad(query: str, db: LocalDB, tts: TTSEngine) -> str:
    try:
        if _SYSTEM == "Windows":
            _run(["notepad.exe"])
            _track_session(
                "notepad",
                app_type="native_app",
                status="running",
                process_name=_APP_PROCESS_CANDIDATES.get("notepad", [""])[0],
            )
            return "Opening Notepad."

        if _SYSTEM == "Darwin":
            _run(["open", "-a", "TextEdit"])
            _track_session("notepad", app_type="native_app", status="running", process_name="TextEdit")
            return "Opening TextEdit."

        # Linux: try common text editors.
        for candidate in (["gedit"], ["kate"], ["xed"], ["mousepad"], ["nano"]):
            try:
                _run(candidate)
                proc_name = candidate[0] if candidate else ""
                _track_session("notepad", app_type="native_app", status="running", process_name=proc_name)
                return "Opening text editor."
            except Exception:
                continue
    except Exception as exc:
        logger.error("Notepad/text editor open error: %s", exc)

    return "I couldn't open a text editor on this system."


# ── Connector-backed Actions ──────────────────────────────────────────────────

def _try_parse_json_payload(query: str) -> dict:
    text = (query or "").strip()
    if not text:
        return {}
    if not text.startswith("{"):
        return {}
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def handle_email_send(query: str, db: LocalDB, tts: TTSEngine) -> str:
    payload = _try_parse_json_payload(query)
    mode = str(payload.get("mode", "send")).lower().strip() if payload else "send"
    to_addr = str(payload.get("to", "")).strip() if payload else ""
    subject = str(payload.get("subject", "")).strip() if payload else ""
    body = str(payload.get("body", "")).strip() if payload else ""

    if not payload:
        to_addr, parsed_subject, parsed_body = _parse_gmail_compose_query(query)
        subject = subject or parsed_subject
        body = body or parsed_body

    if not to_addr:
        return "Please tell me the recipient email address."
    if not subject:
        subject = "Update"
    if not body:
        return "Please provide the email body so I can send it."

    if mode == "draft":
        result = _GMAIL_CONNECTOR.create_draft(to_addr=to_addr, subject=subject, body=body)
        if result.ok:
            return "Draft created in Gmail."

        # Fallback: open compose UI with prefilled fields
        _open_url(GmailAPIConnector.compose_url(to_addr=to_addr, subject=subject, body=body))
        return "I could not create an API draft, so I opened Gmail compose with your draft."

    result = _GMAIL_CONNECTOR.send_message(to_addr=to_addr, subject=subject, body=body)
    if result.ok:
        return "Email sent successfully."

    _open_url(GmailAPIConnector.compose_url(to_addr=to_addr, subject=subject, body=body))
    return "I could not send via API, so I opened Gmail compose with the prepared email."


def _parse_event_payload(query: str) -> dict:
    payload = _try_parse_json_payload(query)
    if payload:
        return payload

    text = (query or "").strip()
    if not text:
        return {}

    now = datetime.now()
    base_date = now.date()
    if "tomorrow" in text.lower():
        base_date = (now + timedelta(days=1)).date()

    tm = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", text, flags=re.IGNORECASE)
    if not tm:
        return {}
    hour = int(tm.group(1))
    minute = int(tm.group(2) or "0")
    mer = tm.group(3).lower()
    if mer == "pm" and hour != 12:
        hour += 12
    if mer == "am" and hour == 12:
        hour = 0

    start_dt = datetime.combine(base_date, datetime.min.time()).replace(hour=hour, minute=minute)

    dur_match = re.search(
        r"\bfor\s+(\d+)\s*(minute|minutes|min|hour|hours|hr)\b",
        text,
        flags=re.IGNORECASE,
    )
    if dur_match:
        qty = int(dur_match.group(1))
        unit = dur_match.group(2).lower()
        delta = timedelta(hours=qty) if unit.startswith("h") else timedelta(minutes=qty)
    else:
        delta = timedelta(hours=1)
    end_dt = start_dt + delta

    summary = re.sub(
        r"\b(create|add|schedule|set)\b|\b(calendar|event|meeting)\b|\btomorrow\b|"
        r"\bfor\s+\d+\s*(?:minute|minutes|min|hour|hours|hr)\b|\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    summary = re.sub(r"\s+", " ", summary).strip(" .,:;")
    if not summary:
        summary = "New event"

    return {
        "summary": summary,
        "start": start_dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "end": end_dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "timezone": "Asia/Kolkata",
        "description": "",
    }


def _calendar_window_from_query(query: str) -> tuple[datetime, datetime, str]:
    now = datetime.now().astimezone()
    lowered = (query or "").lower()

    if "today" in lowered:
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        end = start + timedelta(days=1)
        return start, end, "today"

    if "tomorrow" in lowered:
        start = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        end = start + timedelta(days=1)
        return start, end, "tomorrow"

    if "week" in lowered:
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        end = start + timedelta(days=7)
        return start, end, "this week"

    # Default window: next 7 days.
    start = now
    end = now + timedelta(days=7)
    return start, end, "in the next 7 days"


def _calendar_item_start_text(item: dict[str, Any]) -> str:
    start = item.get("start") or {}
    raw = (
        str(start.get("dateTime", "")).strip()
        or str(start.get("date", "")).strip()
    )
    if not raw:
        return "unknown time"

    cleaned = raw.replace("T", " ").replace("Z", "")
    return cleaned[:16] if len(cleaned) >= 16 else cleaned


def handle_calendar_list(query: str, db: LocalDB, tts: TTSEngine) -> str:
    start, end, label = _calendar_window_from_query(query)
    result = _CALENDAR_CONNECTOR.list_events(
        start_iso=start.isoformat(),
        end_iso=end.isoformat(),
        max_results=10,
    )
    if not result.ok:
        return (
            "I could not fetch your calendar events right now. "
            "Please check your calendar API access token."
        )

    data = result.data if isinstance(result.data, dict) else {}
    items = data.get("items", []) if isinstance(data, dict) else []
    if not items:
        return f"You have no calendar events {label}."

    previews: list[str] = []
    for item in items[:3]:
        summary = str(item.get("summary", "Untitled event")).strip() or "Untitled event"
        start_txt = _calendar_item_start_text(item)
        previews.append(f"{start_txt} - {summary}")

    lead = f"You have {len(items)} calendar event{'s' if len(items) != 1 else ''} {label}."
    return lead + " Next: " + "; ".join(previews) + "."


def handle_calendar_create(query: str, db: LocalDB, tts: TTSEngine) -> str:
    payload = _parse_event_payload(query)
    if not payload:
        return (
            "Please provide event details like title and time, for example: "
            "'Schedule team meeting tomorrow 4 PM for 1 hour.'"
        )

    summary = str(payload.get("summary", "")).strip() or "New event"
    start_iso = str(payload.get("start", "")).strip()
    end_iso = str(payload.get("end", "")).strip()
    timezone = str(payload.get("timezone", "Asia/Kolkata")).strip() or "Asia/Kolkata"
    description = str(payload.get("description", "")).strip()

    if not start_iso or not end_iso:
        return "I need both start and end date-time to create the calendar event."

    result = _CALENDAR_CONNECTOR.create_event(
        summary=summary,
        start_iso=start_iso,
        end_iso=end_iso,
        description=description,
        timezone=timezone,
    )
    if result.ok:
        return f"Calendar event created: {summary}."

    return (
        "I could not create the calendar event via API. "
        "Please check your calendar access token and permissions."
    )


def _extract_note_content(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return ""

    patterns = (
        r"^\s*(?:add|save|write|store|remember)\s+(?:this\s+)?(?:to\s+)?notes?\s*[:\-]?\s*(.+)$",
        r"^\s*notes?\s*[:\-]\s*(.+)$",
        r"^\s*save\s+this\s+note\s+about\s+(.+)$",
    )
    for pattern in patterns:
        match = re.search(pattern, raw, flags=re.IGNORECASE)
        if match:
            content = match.group(1).strip(" .,:;")
            if content:
                return content

    return raw


def handle_notes_create(query: str, db: LocalDB, tts: TTSEngine) -> str:
    payload = _try_parse_json_payload(query)
    title = str(payload.get("title", "")).strip() if payload else ""
    content = str(payload.get("content", "")).strip() if payload else _extract_note_content(query)

    if not content:
        return "Please tell me what note to save."

    result = _NOTES_CONNECTOR.create_note(content=content, title=title)
    if result.ok:
        return "Note saved successfully."
    return "I couldn't save the note right now."


# ── Google Search ─────────────────────────────────────────────────────────────

def handle_google_search(query: str, db: LocalDB, tts: TTSEngine) -> str:
    if not query or query == "none":
        _open_url("https://www.google.com")
        return "Opening Google."
    _open_url(f"https://www.google.com/search?q={quote_plus(query)}")
    return f"Searching Google for {query}."


# ── System Controls ───────────────────────────────────────────────────────────

def handle_volume(query: str, db: LocalDB, tts: TTSEngine) -> str:
    lowered = query.lower().strip()
    try:
        if _SYSTEM == "Windows":
            from ctypes import cast, POINTER
            from comtypes import CLSCTX_ALL  # type: ignore
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume  # type: ignore

            device = AudioUtilities.GetSpeakers()
            if device is None:
                raise RuntimeError("No default speaker device found.")

            # Newer pycaw returns AudioDevice with EndpointVolume pointer.
            volume = getattr(device, "EndpointVolume", None)
            if volume is None:
                # Backward-compatible path for older wrappers exposing Activate.
                activate = getattr(device, "Activate", None)
                if not callable(activate):
                    raise RuntimeError("No supported endpoint volume API.")
                interface = activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                volume = cast(interface, POINTER(IAudioEndpointVolume))

            if lowered == "mute":
                volume.SetMute(1, None)
                return "Volume muted."
            if lowered == "unmute":
                volume.SetMute(0, None)
                return "Volume unmuted."

            current = volume.GetMasterVolumeLevelScalar()
            if lowered in ("up", "increase", "louder"):
                new_vol = min(1.0, current + 0.1)
            elif lowered in ("down", "decrease", "quieter", "lower"):
                new_vol = max(0.0, current - 0.1)
            else:
                # Accept "40", "40%", or "set volume to 40".
                pct_match = re.search(r"\b(\d{1,3})\b", lowered)
                if not pct_match:
                    return "I didn't understand that volume command."
                pct = max(0, min(100, int(pct_match.group(1))))
                new_vol = pct / 100.0

            if new_vol == current:
                return f"Volume already at {int(round(current * 100))} percent."

            volume.SetMasterVolumeLevelScalar(new_vol, None)
            return f"Volume set to {int(round(new_vol * 100))} percent."

        elif _SYSTEM == "Linux":
            cmd_map = {
                "up": "amixer -D pulse sset Master 10%+",
                "down": "amixer -D pulse sset Master 10%-",
                "mute": "amixer -D pulse sset Master mute",
                "unmute": "amixer -D pulse sset Master unmute",
            }
            cmd = cmd_map.get(lowered)
            if cmd:
                os.system(cmd)
                return f"Volume {lowered}."

            pct_match = re.search(r"\b(\d{1,3})\b", lowered)
            if pct_match:
                pct = max(0, min(100, int(pct_match.group(1))))
                os.system(f"amixer -D pulse sset Master {pct}%")
                return f"Volume set to {pct} percent."
            else:
                return "I didn't understand that volume command."

    except Exception as exc:
        logger.error("Volume control error: %s", exc)
    return "Volume control unavailable on this system."


def handle_brightness(query: str, db: LocalDB, tts: TTSEngine) -> str:
    lowered = query.lower().strip()
    try:
        if _SYSTEM == "Windows":
            import wmi  # type: ignore
            c = wmi.WMI(namespace="wmi")
            methods = c.WmiMonitorBrightnessMethods()[0]
            current = c.WmiMonitorBrightness()[0].CurrentBrightness

            if lowered in ("up", "increase"):
                new_b = min(100, current + 10)
            elif lowered in ("down", "decrease"):
                new_b = max(0, current - 10)
            elif re.match(r"^\d+$", lowered):
                new_b = int(lowered)
            else:
                return "I didn't understand that brightness command."

            methods.WmiSetBrightness(new_b, 0)
            return f"Brightness set to {new_b} percent."

        elif _SYSTEM == "Linux":
            step = 10
            if lowered in ("up", "increase"):
                os.system(f"brightnessctl set +{step}%")
            elif lowered in ("down", "decrease"):
                os.system(f"brightnessctl set {step}%-")
            elif re.match(r"^\d+$", lowered):
                os.system(f"brightnessctl set {lowered}%")
            return f"Brightness adjusted."

    except Exception as exc:
        logger.error("Brightness error: %s", exc)
    return "Brightness control is unavailable on this system."


def handle_power(query: str, db: LocalDB, tts: TTSEngine) -> str:
    lowered = query.lower().strip()
    if _SYSTEM == "Windows":
        cmds = {
            "lock":     "rundll32.exe user32.dll,LockWorkStation",
            "sleep":    "rundll32.exe powrprof.dll,SetSuspendState 0,1,0",
            "shutdown": "shutdown /s /t 10",
            "restart":  "shutdown /r /t 10",
        }
    elif _SYSTEM == "Darwin":
        cmds = {
            "lock":     "pmset displaysleepnow",
            "sleep":    "pmset sleepnow",
            "shutdown": "sudo shutdown -h now",
            "restart":  "sudo shutdown -r now",
        }
    else:
        cmds = {
            "lock":     "xdg-screensaver lock",
            "sleep":    "systemctl suspend",
            "shutdown": "shutdown -h now",
            "restart":  "shutdown -r now",
        }

    cmd = cmds.get(lowered)
    if not cmd:
        return f"I don't know how to {query}."

    tts.speak(f"Going to {lowered} now.")
    time.sleep(1.5)
    os.system(cmd)
    return ""


# ── File Search ───────────────────────────────────────────────────────────────

def handle_file_search(query: str, db: LocalDB, tts: TTSEngine) -> str:
    if not query or query == "none":
        return "What file would you like me to find?"

    search_roots = [
        os.path.expanduser("~"),
        os.path.expanduser("~/Documents"),
        os.path.expanduser("~/Downloads"),
        os.path.expanduser("~/Desktop"),
    ]

    found: list[str] = []
    query_lower = query.lower()

    for root in search_roots:
        if not os.path.exists(root):
            continue
        try:
            for dirpath, _, filenames in os.walk(root):
                for fname in filenames:
                    if query_lower in fname.lower():
                        found.append(os.path.join(dirpath, fname))
                        if len(found) >= 5:
                            break
                if len(found) >= 5:
                    break
        except PermissionError:
            continue

    if not found:
        return f"I couldn't find any file matching {query}."

    target = found[0]
    try:
        if _SYSTEM == "Windows":
            os.startfile(target)
        elif _SYSTEM == "Darwin":
            _run(["open", target])
        else:
            _run(["xdg-open", target])
        return f"Opening {os.path.basename(target)}."
    except Exception as exc:
        logger.error("File open error: %s", exc)
        return f"Found {os.path.basename(target)} but couldn't open it."


# ── Weather ───────────────────────────────────────────────────────────────────

def handle_weather(query: str, db: LocalDB, tts: TTSEngine) -> str:
    city = query.strip() if query and query not in ("none", "") else None
    if not city:
        city = db.get_memory("preferred_city") or CONFIG.default_city

    wc = CONFIG.weather
    try:
        # Geocode the city
        geo_resp = requests.get(
            wc.geocoding_url,
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=5,
        )
        geo_data = geo_resp.json().get("results", [])
        if not geo_data:
            return f"I couldn't find weather data for {city}."

        lat = geo_data[0]["latitude"]
        lon = geo_data[0]["longitude"]
        name = geo_data[0].get("name", city)

        # Fetch current weather
        wx_resp = requests.get(
            wc.forecast_url,
            params={
                "latitude": lat, "longitude": lon,
                "current_weather": True,
                "hourly": "relativehumidity_2m",
                "timezone": "auto",
            },
            timeout=5,
        )
        wx = wx_resp.json().get("current_weather", {})
        temp   = wx.get("temperature", "?")
        wmo    = wx.get("weathercode", 0)
        wind   = wx.get("windspeed", "?")

        condition = _wmo_to_desc(wmo)
        return (
            f"In {name} it's {temp}°C with {condition}. "
            f"Wind speed is {wind} kilometres per hour."
        )

    except requests.exceptions.ConnectionError:
        return "I can't reach the weather service. Please check your internet."
    except Exception as exc:
        logger.error("Weather error: %s", exc)
        return "I had trouble fetching the weather."


def _wmo_to_desc(code: int) -> str:
    mapping = {
        0: "clear skies", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
        45: "foggy", 48: "icy fog",
        51: "light drizzle", 61: "light rain", 63: "moderate rain", 65: "heavy rain",
        71: "light snow", 73: "moderate snow", 75: "heavy snow",
        80: "rain showers", 81: "moderate showers", 82: "heavy showers",
        95: "thunderstorm", 99: "thunderstorm with hail",
    }
    return mapping.get(code, "mixed conditions")


# ── Timer / Reminder ──────────────────────────────────────────────────────────

def handle_timer(query: str, db: LocalDB, tts: TTSEngine) -> str:
    seconds = _parse_duration_to_seconds(query)
    if seconds is None:
        return "How long should I set the timer for?"

    def _fire():
        time.sleep(seconds)
        tts.speak(f"Your {query} timer is done!")

    t = threading.Thread(target=_fire, daemon=True, name=f"timer-{seconds}s")
    t.start()

    human = _seconds_to_human(seconds)
    return f"Timer set for {human}."


def _schedule_delayed_tts(tts: TTSEngine, seconds: int, text: str, *, name: str) -> None:
    def _fire():
        time.sleep(max(1, seconds))
        tts.speak(text)

    threading.Thread(target=_fire, daemon=True, name=name).start()


def _parse_clock_reminder_target(query: str, base_iso: str = "") -> Optional[datetime]:
    lowered = (query or "").lower().strip()
    if not lowered:
        return None

    now = datetime.now().astimezone()
    base_dt: Optional[datetime] = None
    if base_iso:
        try:
            base_dt = datetime.fromisoformat(base_iso)
            if base_dt.tzinfo is None:
                base_dt = base_dt.replace(tzinfo=now.tzinfo)
        except Exception:
            base_dt = None

    time_match = re.search(
        r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b",
        lowered,
        flags=re.IGNORECASE,
    )

    hour = 9
    minute = 0
    if time_match:
        hour = int(time_match.group(1))
        minute = int(time_match.group(2) or "0")
        mer = str(time_match.group(3)).lower()
        if mer == "pm" and hour != 12:
            hour += 12
        if mer == "am" and hour == 12:
            hour = 0
    elif base_dt is not None:
        hour = base_dt.hour
        minute = base_dt.minute
    elif not re.search(r"\b(today|tomorrow|day after)\b", lowered):
        return None

    if "day after tomorrow" in lowered:
        target_date = (now + timedelta(days=2)).date()
    elif "day after" in lowered:
        if base_dt is not None:
            target_date = (base_dt + timedelta(days=1)).date()
        else:
            target_date = (now + timedelta(days=2)).date()
    elif "tomorrow" in lowered:
        target_date = (now + timedelta(days=1)).date()
    elif "today" in lowered:
        target_date = now.date()
    else:
        target_date = now.date()

    target = datetime.combine(
        target_date,
        datetime.min.time(),
        tzinfo=now.tzinfo,
    ).replace(hour=hour, minute=minute)

    if "today" not in lowered and "tomorrow" not in lowered and "day after" not in lowered:
        if target <= now:
            target += timedelta(days=1)

    return target


def _extract_reminder_message(query: str) -> str:
    text = (query or "").strip()
    if not text:
        return ""

    match = re.search(r"\b(?:to|about)\s+(.+)$", text, flags=re.IGNORECASE)
    if not match:
        return ""
    message = match.group(1).strip(" .,:;")
    if not message:
        return ""
    if message.lower() == text.lower():
        return ""
    return message


def handle_reminder(query: str, db: LocalDB, tts: TTSEngine) -> str:
    raw = (query or "").strip()
    base_target_iso = db.get_memory("last_reminder_target_iso") or ""
    last_message = db.get_memory("last_reminder_message") or ""

    if not raw or raw.lower() in {"none", "set reminder", "reminder"}:
        if not base_target_iso:
            return "Please tell me when to remind you, for example: set reminder for 3 PM."
        try:
            target = datetime.fromisoformat(base_target_iso)
        except Exception:
            return "Please tell me when to remind you, for example: set reminder for 3 PM."
        now = datetime.now(target.tzinfo or datetime.now().astimezone().tzinfo)
        seconds = max(1, int((target - now).total_seconds()))
        message = last_message or "This is your reminder."
        _schedule_delayed_tts(tts, seconds, f"Reminder: {message}", name="reminder-followup")
        return f"Reminder reused for {_seconds_to_human(seconds)} from now: {message}."

    # Duration style reminder: "5 minutes to drink water"
    match = re.search(
        r"(.+?)\s+(?:to|for|about)\s+(.+)",
        raw,
        flags=re.IGNORECASE,
    )
    if match:
        time_part = match.group(1).strip()
        msg_part = match.group(2).strip(" .,:;")
        seconds = _parse_duration_to_seconds(time_part)
        if seconds is not None:
            _schedule_delayed_tts(tts, seconds, f"Reminder: {msg_part}", name=f"reminder-{seconds}s")
            target = datetime.now().astimezone() + timedelta(seconds=seconds)
            db.set_memory("last_reminder_target_iso", target.isoformat())
            db.set_memory("last_reminder_message", msg_part)
            return f"Reminder set for {_seconds_to_human(seconds)}: {msg_part}."

    # Clock-time reminder: "3 PM", "tomorrow 3 PM", "make it the day after"
    target = _parse_clock_reminder_target(raw, base_iso=base_target_iso)
    if target is not None:
        now = datetime.now(target.tzinfo or datetime.now().astimezone().tzinfo)
        seconds = max(1, int((target - now).total_seconds()))
        msg_part = _extract_reminder_message(raw) or last_message or "This is your reminder."
        msg_part = msg_part.strip(" \t\r\n")
        msg_spoken = msg_part.rstrip(".!?")
        _schedule_delayed_tts(tts, seconds, f"Reminder: {msg_part}", name="reminder-clock")
        db.set_memory("last_reminder_target_iso", target.isoformat())
        db.set_memory("last_reminder_message", msg_part)
        stamp = target.strftime("%I:%M %p on %d %b").lstrip("0")
        return f"Reminder set for {stamp}: {msg_spoken}."

    return "Please say the reminder like: 'set reminder for 3 PM' or '10 minutes to drink water'."


def _parse_duration_to_seconds(text: str) -> Optional[int]:
    text = text.lower().strip()
    patterns = [
        (r"(\d+)\s*(?:h|hr|hour|hours)",   3600),
        (r"(\d+)\s*(?:m|min|minute|minutes)", 60),
        (r"(\d+)\s*(?:s|sec|second|seconds)", 1),
    ]
    total = 0
    found = False
    for pat, multiplier in patterns:
        m = re.search(pat, text)
        if m:
            total += int(m.group(1)) * multiplier
            found = True
    return total if found else None


def _seconds_to_human(s: int) -> str:
    if s >= 3600:
        return f"{s // 3600} hour{'s' if s // 3600 > 1 else ''}"
    if s >= 60:
        return f"{s // 60} minute{'s' if s // 60 > 1 else ''}"
    return f"{s} second{'s' if s > 1 else ''}"


# ── Calculator ────────────────────────────────────────────────────────────────

_SAFE_NAMES = {
    k: v for k, v in math.__dict__.items() if not k.startswith("_")
}
_SAFE_NAMES.update({"abs": abs, "round": round})

_ALLOWED_CALC = re.compile(r"^[\d\s\+\-\*/\(\)\.\,\%\^]+$")
_DISALLOWED = ("import", "exec", "eval", "__", "open", "os", "sys")

_UNIT_ALIASES = {
    # Length
    "m": "m", "meter": "m", "meters": "m",
    "km": "km", "kms": "km", "kilometer": "km", "kilometers": "km",
    "mi": "mi", "mile": "mi", "miles": "mi",
    "ft": "ft", "foot": "ft", "feet": "ft",
    "in": "in", "inch": "in", "inches": "in",
    # Weight
    "kg": "kg", "kgs": "kg", "kilogram": "kg", "kilograms": "kg",
    "g": "g", "gram": "g", "grams": "g",
    "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb",
    # Temperature
    "c": "c", "celsius": "c", "centigrade": "c",
    "f": "f", "fahrenheit": "f",
}

_UNIT_DIMENSION = {
    "m": "length", "km": "length", "mi": "length", "ft": "length", "in": "length",
    "kg": "weight", "g": "weight", "lb": "weight",
    "c": "temp", "f": "temp",
}

_UNIT_TO_BASE = {
    # length base: meter
    "m": 1.0,
    "km": 1000.0,
    "mi": 1609.344,
    "ft": 0.3048,
    "in": 0.0254,
    # weight base: kilogram
    "kg": 1.0,
    "g": 0.001,
    "lb": 0.45359237,
}

_UNIT_DISPLAY = {
    "m": "meters",
    "km": "kilometers",
    "mi": "miles",
    "ft": "feet",
    "in": "inches",
    "kg": "kilograms",
    "g": "grams",
    "lb": "pounds",
    "c": "Celsius",
    "f": "Fahrenheit",
}


def _try_unit_conversion(text: str) -> Optional[str]:
    """
    Handle commands like:
      - "5 kms to miles"
      - "10 c to f"
      - "2.2 lb in kg"
    """
    match = re.match(
        r"^\s*(?:convert|change|translate)?\s*(-?\d+(?:\.\d+)?)\s*([a-zA-Z]+)\s*(?:to|in)\s*([a-zA-Z]+)\s*$",
        text.strip(),
        flags=re.IGNORECASE,
    )
    if not match:
        return None

    value = float(match.group(1))
    from_raw = match.group(2).lower()
    to_raw = match.group(3).lower()

    from_unit = _UNIT_ALIASES.get(from_raw)
    to_unit = _UNIT_ALIASES.get(to_raw)
    if not from_unit or not to_unit:
        return None

    from_dim = _UNIT_DIMENSION.get(from_unit)
    to_dim = _UNIT_DIMENSION.get(to_unit)
    if from_dim != to_dim:
        return "I can only convert between units of the same type."

    if from_unit == to_unit:
        return (
            f"{_format_num(value)} {_UNIT_DISPLAY[from_unit]} is "
            f"{_format_num(value)} {_UNIT_DISPLAY[to_unit]}."
        )

    if from_dim == "temp":
        converted = _convert_temperature(value, from_unit, to_unit)
    else:
        base_value = value * _UNIT_TO_BASE[from_unit]
        converted = base_value / _UNIT_TO_BASE[to_unit]

    return (
        f"{_format_num(value)} {_UNIT_DISPLAY[from_unit]} is "
        f"{_format_num(converted)} {_UNIT_DISPLAY[to_unit]}."
    )


def _convert_temperature(value: float, from_unit: str, to_unit: str) -> float:
    if from_unit == "c" and to_unit == "f":
        return (value * 9.0 / 5.0) + 32.0
    if from_unit == "f" and to_unit == "c":
        return (value - 32.0) * 5.0 / 9.0
    return value


def _format_num(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.4f}".rstrip("0").rstrip(".")


def handle_calculator(query: str, db: LocalDB, tts: TTSEngine) -> str:
    expr = query.strip()

    # Sanity check
    if any(d in expr.lower() for d in _DISALLOWED):
        return "I can't evaluate that expression."

    # Natural-language unit conversion (e.g., "5 kms to miles")
    conversion = _try_unit_conversion(expr)
    if conversion:
        return conversion

    # Replace ^ with ** for Python
    expr = expr.replace("^", "**")
    # Replace 'x' with '*' for multiplication
    expr = re.sub(r"(\d)\s*x\s*(\d)", r"\1*\2", expr)

    try:
        result = eval(expr, {"__builtins__": {}}, _SAFE_NAMES)  # noqa: S307
        if isinstance(result, float) and result == int(result):
            result = int(result)
        return f"The answer is {result}."
    except Exception as exc:
        logger.debug("Calc error for %r: %s", expr, exc)
        return f"I couldn't compute that expression."


# ── Memory ────────────────────────────────────────────────────────────────────

def handle_memory_save(query: str, db: LocalDB, tts: TTSEngine) -> str:
    # query expected: "key=value"
    if "=" not in query:
        return "Please say what to remember in the form 'key is value'."
    key, _, value = query.partition("=")
    key   = key.strip().lower()
    value = value.strip()
    if not key or not value:
        return "I need both a name and a value to remember."
    db.set_memory(key, value)
    return f"Got it, I'll remember that your {key} is {value}."


def handle_memory_recall(query: str, db: LocalDB, tts: TTSEngine) -> str:
    key   = query.strip().lower()
    value = db.get_memory(key)
    if value:
        return f"Your {key} is {value}."
    return f"I don't have anything saved for {key}."


# ── Conversation (pass-through) ───────────────────────────────────────────────

def handle_conversation(query: str, db: LocalDB, tts: TTSEngine) -> str:
    # tts_response is already set by the LLM; nothing extra needed here.
    return ""


# ══════════════════════════════════════════════════════════════════════════════
# HANDLER REGISTRY
# Map action strings → handler functions
# ══════════════════════════════════════════════════════════════════════════════

HANDLER_REGISTRY: Dict[str, HandlerFn] = {
    "youtube":       handle_youtube,
    "spotify":       handle_spotify,
    "telegram":      handle_telegram,
    "gmail":         handle_gmail,
    "email_send":    handle_email_send,
    "calendar_list": handle_calendar_list,
    "calendar_create": handle_calendar_create,
    "notes_create":  handle_notes_create,
    "notepad":       handle_notepad,
    "chrome":        handle_chrome,
    "brave":         handle_brave,
    "edge":          handle_edge,
    "whatsapp":      handle_whatsapp,
    "google_search": handle_google_search,
    "close_control": handle_close_control,
    "volume":        handle_volume,
    "brightness":    handle_brightness,
    "power":         handle_power,
    "file_search":   handle_file_search,
    "weather":       handle_weather,
    "timer":         handle_timer,
    "reminder":      handle_reminder,
    "calculator":    handle_calculator,
    "memory_save":   handle_memory_save,
    "memory_recall": handle_memory_recall,
    "conversation":  handle_conversation,
}


def dispatch(action: str, query: str, db: LocalDB, tts: TTSEngine) -> str:
    """Look up and execute the correct handler. Returns override TTS text."""
    fn = HANDLER_REGISTRY.get(action)
    if fn is None:
        logger.warning("No handler for action %r", action)
        return f"I don't have a handler for {action} yet."
    try:
        return fn(query, db, tts)
    except RuntimeError as exc:
        logger.error("Handler %s failed: %s", action, exc)
        return str(exc)
    except Exception as exc:
        logger.error("Unexpected error in handler %s: %s", action, exc, exc_info=True)
        return "Something went wrong while executing that."
