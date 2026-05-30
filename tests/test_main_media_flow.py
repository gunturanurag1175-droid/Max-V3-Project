from llm_router import RouteResult
from main import MAXAssistant


def test_merge_media_open_play_youtube():
    merged = MAXAssistant._merge_media_open_play(
        ["open youtube", "play interstellar songs"]
    )
    assert merged == ["play interstellar songs on youtube"]


def test_merge_media_open_play_spotify():
    merged = MAXAssistant._merge_media_open_play(
        ["open spotify", "play the weeknd songs"]
    )
    assert merged == ["play the weeknd songs on spotify"]


def test_merge_media_open_play_respects_explicit_other_target():
    merged = MAXAssistant._merge_media_open_play(
        ["open youtube", "play interstellar songs on spotify"]
    )
    assert merged == ["open youtube", "play interstellar songs on spotify"]


def test_merge_media_open_play_does_not_collapse_three_step_lists():
    merged = MAXAssistant._merge_media_open_play(
        ["open youtube", "play interstellar songs", "search google for soundtrack"]
    )
    assert merged == [
        "open youtube",
        "play interstellar songs",
        "search google for soundtrack",
    ]


def test_detect_explicit_media_target_for_you_too_alias():
    assert MAXAssistant._detect_explicit_media_target("play songs on you too") == "youtube"


def test_apply_media_followup_hint_overrides_conversation_for_alias():
    assistant = MAXAssistant.__new__(MAXAssistant)
    result = RouteResult(
        action="conversation",
        query="play interstellar songs on you too",
        tts_response="Playing interstellar songs on YouTube.",
    )

    updated = assistant._apply_media_followup_hint(
        text="play interstellar songs on you too",
        result=result,
        media_hint=None,
    )

    assert updated.action == "youtube"
    assert updated.query == "interstellar songs"
    assert updated.tts_response == "Playing interstellar songs on YouTube."
