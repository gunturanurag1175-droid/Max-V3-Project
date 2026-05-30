from __future__ import annotations

from datetime import datetime, timedelta

import handlers
from connectors.base import ConnectorResult
from llm_router import LLMRouter, RouteResult
from main import MAXAssistant
from planner import TaskPlanner
from text_splitter import split_commands


class _FakeDB:
    def __init__(self) -> None:
        self.memory: dict[str, str] = {}

    def get_memory(self, key: str):
        return self.memory.get(key.strip().lower())

    def set_memory(self, key: str, value: str) -> None:
        self.memory[key.strip().lower()] = value


class _FakeTTS:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text: str, *args, **kwargs) -> None:
        self.spoken.append(text)


def test_split_three_things_prompt_into_three_commands():
    text = "Do three things: open YouTube, play music, and search Google"
    assert split_commands(text) == ["open YouTube", "play music", "search Google"]


def test_split_open_chrome_and_go_to_google():
    text = "Open Chrome and go to Google"
    assert split_commands(text) == ["Open Chrome", "go to Google"]


def test_merge_media_open_search_strips_for_prefix():
    merged = MAXAssistant._merge_media_open_play(
        ["open youtube", "search for cat videos"]
    )
    assert merged == ["play cat videos on youtube"]


def test_router_forces_memory_save_key_value():
    router = LLMRouter()
    parsed = RouteResult(action="conversation", query="none", tts_response="ok")
    out = router._postprocess(
        parsed,
        user_text="Remember my favorite color is blue",
        context="",
    )
    assert out.action == "memory_save"
    assert out.query == "favorite color=blue"


def test_router_forces_memory_recall():
    router = LLMRouter()
    parsed = RouteResult(action="conversation", query="none", tts_response="ok")
    out = router._postprocess(
        parsed,
        user_text="What's my favorite color?",
        context="",
    )
    assert out.action == "memory_recall"
    assert out.query == "favorite color"


def test_router_forces_calendar_list_for_calendar_question():
    router = LLMRouter()
    parsed = RouteResult(action="calendar_create", query="this week", tts_response="ok")
    out = router._postprocess(
        parsed,
        user_text="What's in my calendar this week?",
        context="",
    )
    assert out.action == "calendar_list"
    assert "calendar" in out.query.lower()


def test_router_forces_reminder_action_for_clock_prompt():
    router = LLMRouter()
    parsed = RouteResult(action="conversation", query="none", tts_response="ok")
    out = router._postprocess(
        parsed,
        user_text="Set a reminder for 3 PM",
        context="",
    )
    assert out.action == "reminder"
    assert out.query == "3 PM"


def test_router_uses_search_followup_from_context():
    router = LLMRouter()
    parsed = RouteResult(action="conversation", query="show more", tts_response="ok")
    context = "[Recent conversation:\nUser: Search for London\nMAX: Searching Google for London.\n]"
    out = router._postprocess(parsed, user_text="Show more", context=context)
    assert out.action == "google_search"
    assert out.query == "London"


def test_handle_spotify_understands_next_song_phrase(monkeypatch):
    monkeypatch.setattr(handlers, "_spotify_keystroke", lambda action: True)
    monkeypatch.setattr(handlers, "_track_session", lambda *args, **kwargs: None)
    out = handlers.handle_spotify("next song", _FakeDB(), _FakeTTS())  # type: ignore[arg-type]
    assert out == "Skipping to next track."


def test_handle_youtube_treats_show_me_as_open(monkeypatch):
    opened: list[str] = []
    monkeypatch.setattr(handlers, "_open_url", lambda url: opened.append(url))
    monkeypatch.setattr(handlers, "_track_session", lambda *args, **kwargs: None)
    out = handlers.handle_youtube("Show me YouTube", _FakeDB(), _FakeTTS())  # type: ignore[arg-type]
    assert out == "Opening YouTube."
    assert opened == ["https://www.youtube.com"]


def test_handle_notes_create_extracts_clean_content(monkeypatch):
    captured: list[str] = []

    class _Notes:
        def create_note(self, content: str, title: str = ""):
            captured.append(content)
            return ConnectorResult(ok=True, message="ok")

    monkeypatch.setattr(handlers, "_NOTES_CONNECTOR", _Notes())
    out = handlers.handle_notes_create("Add to notes: buy groceries", _FakeDB(), _FakeTTS())  # type: ignore[arg-type]
    assert out == "Note saved successfully."
    assert captured == ["buy groceries"]


def test_handle_calendar_list_formats_events(monkeypatch):
    class _Calendar:
        def list_events(self, start_iso: str, end_iso: str, max_results: int = 10):
            return ConnectorResult(
                ok=True,
                message="ok",
                data={
                    "items": [
                        {"summary": "Team Standup", "start": {"dateTime": "2026-04-27T09:30:00+05:30"}},
                        {"summary": "Design Review", "start": {"dateTime": "2026-04-28T14:00:00+05:30"}},
                    ]
                },
            )

    monkeypatch.setattr(handlers, "_CALENDAR_CONNECTOR", _Calendar())
    out = handlers.handle_calendar_list("what's in my calendar this week", _FakeDB(), _FakeTTS())  # type: ignore[arg-type]
    assert "2 calendar events this week" in out
    assert "Team Standup" in out


def test_handle_reminder_supports_clock_time(monkeypatch):
    scheduled: list[tuple[int, str]] = []
    monkeypatch.setattr(
        handlers,
        "_schedule_delayed_tts",
        lambda tts, seconds, text, name: scheduled.append((seconds, text)),
    )
    db = _FakeDB()
    out = handlers.handle_reminder("3 PM", db, _FakeTTS())  # type: ignore[arg-type]
    assert "Reminder set for" in out
    assert scheduled
    assert scheduled[0][0] > 0
    assert "Reminder:" in scheduled[0][1]


def test_handle_reminder_can_shift_to_day_after(monkeypatch):
    scheduled: list[tuple[int, str]] = []
    monkeypatch.setattr(
        handlers,
        "_schedule_delayed_tts",
        lambda tts, seconds, text, name: scheduled.append((seconds, text)),
    )
    db = _FakeDB()
    base = (datetime.now().astimezone() + timedelta(days=1)).replace(hour=15, minute=0, second=0, microsecond=0)
    db.set_memory("last_reminder_target_iso", base.isoformat())
    db.set_memory("last_reminder_message", "check status")

    out = handlers.handle_reminder("Actually, make it the day after", db, _FakeTTS())  # type: ignore[arg-type]
    assert "Reminder set for" in out
    assert scheduled
    updated = datetime.fromisoformat(db.get_memory("last_reminder_target_iso"))
    assert updated.date() == (base + timedelta(days=1)).date()


def test_planner_resolves_contact_email_from_context():
    planner = TaskPlanner()
    result = planner.prepare_email_send(
        "Email John about project update",
        context="[User memory: john_email=john@example.com]",
    )
    assert result.ready is True
    assert "\"to\": \"john@example.com\"" in result.payload_json
