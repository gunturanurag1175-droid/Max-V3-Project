from text_splitter import split_commands


def test_does_not_split_rich_conversation_prompt():
    text = "explained recursion to a 10 year old and then to a software engineer"
    parts = split_commands(text)
    assert parts == [text]


def test_keeps_summary_followup_prompt_atomic():
    text = "summarize this text in 3 bullets and give two follow up questions"
    parts = split_commands(text)
    assert parts == [text]


def test_splits_clear_multi_command_control():
    text = "open youtube and then set volume to 30"
    parts = split_commands(text)
    assert parts == ["open youtube", "set volume to 30"]


def test_splits_open_and_volume_without_then():
    text = "open youtube and set the volume to 40"
    parts = split_commands(text)
    assert parts == ["open youtube", "set the volume to 40"]


def test_splits_open_and_close_followup():
    text = "open youtube and close it"
    parts = split_commands(text)
    assert parts == ["open youtube", "close it"]


def test_does_not_split_music_list_query():
    text = "play shape of you and perfect"
    parts = split_commands(text)
    assert parts == [text]
