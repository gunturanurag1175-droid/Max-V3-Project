from pathlib import Path

import handlers
import pytest
from connectors.gmail_api import GmailAPIConnector
from connectors.notes_api import LocalNotesConnector
from handlers import handle_calendar_create, handle_email_send, handle_spotify, handle_youtube


@pytest.fixture(autouse=True)
def _reset_process_tracking_state():
    handlers._PROCESS_REGISTRY = handlers.ActiveProcessRegistry()
    handlers.ACTIVE_SESSIONS.clear()
    handlers.LAST_ACTIVE_APP = None
    handlers._sync_tracking_cache()
    yield
    handlers._PROCESS_REGISTRY = handlers.ActiveProcessRegistry()
    handlers.ACTIVE_SESSIONS.clear()
    handlers.LAST_ACTIVE_APP = None
    handlers._sync_tracking_cache()


def test_gmail_compose_url_contains_prefill_fields():
    url = GmailAPIConnector.compose_url(
        to_addr="test@example.com",
        subject="Status Update",
        body="All good",
    )
    assert "mail.google.com" in url
    assert "test%40example.com" in url
    assert "Status+Update" in url


def test_local_notes_connector_writes_file(tmp_path: Path):
    notes_file = tmp_path / "notes.jsonl"
    connector = LocalNotesConnector(notes_file=notes_file)
    result = connector.create_note("Finish upgrade plan", title="TODO")
    assert result.ok
    assert notes_file.exists()
    content = notes_file.read_text(encoding="utf-8")
    assert "Finish upgrade plan" in content


def test_handle_email_send_requires_recipient():
    result = handle_email_send("send email about project status", None, None)  # type: ignore[arg-type]
    assert "recipient email" in result.lower()


def test_handle_calendar_create_requires_details_when_unparseable():
    result = handle_calendar_create("create event sometime", None, None)  # type: ignore[arg-type]
    assert "provide event details" in result.lower()


def test_handle_spotify_open_none_opens_spotify(monkeypatch):
    monkeypatch.setattr(handlers, "_open_spotify_home", lambda: True)
    result = handle_spotify("none", None, None)  # type: ignore[arg-type]
    assert result == "Opening Spotify."


def test_handle_spotify_play_query_strips_play_prefix(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(handlers, "_spotify_try_native_search_play", lambda q: False)
    monkeypatch.setattr(handlers, "_open_spotify_search", lambda q: calls.append(q) or True)

    result = handle_spotify("play weekend songs", None, None)  # type: ignore[arg-type]

    assert calls == ["weekend songs"]
    assert result == "Opening Spotify search for weekend songs."


def test_handle_spotify_play_query_uses_native_autoplay_when_available(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(
        handlers,
        "_spotify_try_native_search_play",
        lambda q: calls.append(q) or True,
    )
    monkeypatch.setattr(handlers, "_open_spotify_search", lambda q: False)

    result = handle_spotify("play weekend songs", None, None)  # type: ignore[arg-type]

    assert calls == ["weekend songs"]
    assert result == "Playing weekend songs on Spotify."


def test_open_spotify_search_uses_percent_encoding(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(handlers, "_SYSTEM", "Windows")
    monkeypatch.setattr(handlers.os, "startfile", lambda uri: calls.append(uri))

    ok = handlers._open_spotify_search("the weekend songs")

    assert ok is True
    assert calls == ["spotify:search:the%20weekend%20songs"]


def test_escape_windows_sendkeys_escapes_special_characters():
    escaped = handlers._escape_windows_sendkeys("a+b^c%~[]{}()")
    assert escaped == "a{+}b{^}c{%}{~}{[}{]}{{}{}}{(}{)}"


def test_spotify_windows_sendkeys_returns_true_on_zero_exit(monkeypatch):
    class _Result:
        returncode = 0

    calls: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        calls.append(cmd)
        return _Result()

    monkeypatch.setattr(handlers.subprocess, "run", _fake_run)

    ok = handlers._spotify_try_windows_sendkeys_play("weekend songs")

    assert ok is True
    assert calls
    assert calls[0][:3] == ["powershell", "-NoProfile", "-Command"]
    assert "weekend songs" in calls[0][3]


def test_spotify_native_play_uses_windows_sendkeys_path(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(handlers, "_SYSTEM", "Windows")
    monkeypatch.setattr(handlers, "_open_spotify_home", lambda: True)
    monkeypatch.setattr(
        handlers,
        "_spotify_try_windows_sendkeys_play",
        lambda q: calls.append(q) or True,
    )

    ok = handlers._spotify_try_native_search_play("weekend songs")

    assert ok is True
    assert calls == ["weekend songs"]


def test_extract_first_youtube_video_id():
    html = 'xxx "videoId":"AbCdEf12345" yyy "videoId":"ZzYyXx98765"'
    assert handlers._extract_first_youtube_video_id(html) == "AbCdEf12345"


def test_handle_youtube_plays_when_resolver_returns_video(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(
        handlers,
        "_resolve_youtube_video",
        lambda q: ("https://www.youtube.com/watch?v=AbCdEf12345&autoplay=1", "Arijit Hits"),
    )
    monkeypatch.setattr(handlers, "_open_url", lambda url: calls.append(url))

    result = handle_youtube("arijit songs", None, None)  # type: ignore[arg-type]

    assert calls == ["https://www.youtube.com/watch?v=AbCdEf12345&autoplay=1"]
    assert result == "Playing Arijit Hits on YouTube."


def test_handle_youtube_falls_back_to_search_when_no_video(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(handlers, "_resolve_youtube_video", lambda q: ("", q))
    monkeypatch.setattr(handlers, "_open_url", lambda url: calls.append(url))

    result = handle_youtube("arijit songs", None, None)  # type: ignore[arg-type]

    assert calls == ["https://www.youtube.com/results?search_query=arijit+songs"]
    assert result == "Searching YouTube for arijit songs."


def test_handle_close_control_uses_last_active_for_close_it(monkeypatch):
    monkeypatch.setattr(
        handlers,
        "close_last_active",
        lambda: {"status": "success", "message": "Closed spotify."},
    )
    result = handlers.handle_close_control("close it", None, None)  # type: ignore[arg-type]
    assert result == "Closed spotify."


def test_handle_close_control_maps_stop_song_to_last_media(monkeypatch):
    handlers._track_session("youtube", app_type="media", status="playing")
    called: list[str] = []

    def _fake_stop_media(app_name: str):
        called.append(app_name)
        return {"status": "success", "message": "Stopped YouTube playback."}

    monkeypatch.setattr(handlers, "stop_media", _fake_stop_media)
    result = handlers.handle_close_control("stop song", None, None)  # type: ignore[arg-type]

    assert called == ["youtube"]
    assert result == "Stopped YouTube playback."


def test_close_app_clears_tracked_session_on_success(monkeypatch):
    handlers._track_session("notepad", app_type="native_app", process_name="notepad.exe")
    monkeypatch.setattr(handlers, "_terminate_process_name", lambda name, retries=2, delay=0.35: True)

    result = handlers.close_app("notepad")

    assert result["status"] == "success"
    assert "notepad" not in handlers.ACTIVE_SESSIONS


def test_close_youtube_uses_browser_fallback_when_pause_unavailable(monkeypatch):
    handlers._track_session("youtube", app_type="media", status="playing")

    monkeypatch.setattr(handlers, "_spotify_keystroke", lambda action: False)
    monkeypatch.setattr(
        handlers,
        "_is_process_running",
        lambda name: (name or "").lower() == "chrome.exe",
    )
    monkeypatch.setattr(
        handlers,
        "_terminate_process_name",
        lambda name, retries=2, delay=0.35: (name or "").lower() == "chrome.exe",
    )

    result = handlers.handle_close_control("close youtube", None, None)  # type: ignore[arg-type]

    assert "youtube" in result.lower()
    assert "youtube" not in handlers.ACTIVE_SESSIONS
