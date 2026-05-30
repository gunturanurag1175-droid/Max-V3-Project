from planner import TaskPlanner


def test_extract_email_from_standard_format():
    assert TaskPlanner._extract_email("send email to test@example.com") == "test@example.com"


def test_extract_email_from_spoken_at_dot_format():
    text = "send email to test at example dot com about tomorrow update"
    assert TaskPlanner._extract_email(text) == "test@example.com"


def test_extract_email_from_glued_at_format():
    assert TaskPlanner._extract_email("the email is testatexample.com") == "test@example.com"


def test_extract_email_from_adderate_format():
    assert TaskPlanner._extract_email("email to testadderateexample.com") == "test@example.com"


def test_prepare_email_send_ready_with_spoken_email_and_body():
    planner = TaskPlanner()
    result = planner.prepare_email_send(
        "send email to test at example dot com subject Demo body tomorrow moved to 4 pm",
        context="",
    )
    assert result.ready is True
    assert "\"to\": \"test@example.com\"" in result.payload_json
