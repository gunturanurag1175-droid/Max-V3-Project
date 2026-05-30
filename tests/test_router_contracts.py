from llm_router import LLMRouter, RouteResult


def test_parse_valid_json_contract():
    router = LLMRouter()
    raw = '{"action":"gmail","query":"open","tts_response":"Opening Gmail."}'
    result = router._parse(raw)
    assert result.action == "gmail"
    assert result.query == "open"
    assert "Opening" in result.tts_response


def test_parse_missing_required_key_falls_back():
    router = LLMRouter()
    raw = '{"action":"gmail","query":"open"}'
    result = router._parse(raw)
    assert result.action == "conversation"
    assert "repeat" in result.tts_response.lower() or "understand" in result.tts_response.lower()


def test_postprocess_forces_connector_email_action():
    router = LLMRouter()
    parsed = RouteResult(action="conversation", query="none", tts_response="ok")
    out = router._postprocess(parsed, user_text="send email to a@b.com about status", context="")
    assert out.action == "email_send"
    assert out.query == "send email to a@b.com about status"


def test_postprocess_forces_close_control_action():
    router = LLMRouter()
    parsed = RouteResult(action="conversation", query="none", tts_response="ok")
    out = router._postprocess(parsed, user_text="close youtube", context="")
    assert out.action == "close_control"
    assert out.query == "close youtube"


def test_postprocess_does_not_override_power_shutdown():
    router = LLMRouter()
    parsed = RouteResult(action="power", query="shutdown", tts_response="Shutting down.")
    out = router._postprocess(parsed, user_text="shutdown laptop", context="")
    assert out.action == "power"


def test_looks_like_non_answer_flags_brain_diagnostic_reply():
    assert LLMRouter._looks_like_non_answer(
        "I can't reach my brain right now. Is Ollama running?",
        "hello max",
    )


def test_postprocess_retries_non_answer_and_uses_improved_reply(monkeypatch):
    router = LLMRouter()
    parsed = RouteResult(
        action="conversation",
        query="hello max",
        tts_response="I can't reach my brain right now. Is Ollama running?",
    )
    monkeypatch.setattr(
        router,
        "_retry_conversation_response",
        lambda query, context: "Hello! I am here and ready to help.",
    )

    out = router._postprocess(parsed, user_text="hello max", context="")

    assert out.action == "conversation"
    assert out.tts_response == "Hello! I am here and ready to help."


def test_postprocess_non_answer_uses_clear_fallback_when_retry_fails(monkeypatch):
    router = LLMRouter()
    parsed = RouteResult(
        action="conversation",
        query="hello max",
        tts_response="I can't reach my brain right now. Is Ollama running?",
    )
    monkeypatch.setattr(router, "_retry_conversation_response", lambda query, context: "")

    out = router._postprocess(parsed, user_text="hello max", context="")

    assert out.action == "conversation"
    assert out.tts_response == "I did not get a clear answer for that. Please try again."
