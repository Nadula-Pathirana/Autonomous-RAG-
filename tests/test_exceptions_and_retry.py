import pytest

from autonomous_rag.exceptions import friendly_error, is_transient
from autonomous_rag.llm import candidates, should_fallback
from autonomous_rag.utils import with_retry


def test_rate_limit_is_transient():
    assert is_transient(RuntimeError("Error 429: rate limit exceeded"))


def test_bad_key_is_not_transient():
    assert not is_transient(RuntimeError("401 invalid api key"))


def test_friendly_messages():
    assert "rate-limited" in friendly_error(RuntimeError("429 rate limit"))
    assert "API key" in friendly_error(RuntimeError("401 Unauthorized"))
    assert "invalid tool call" in friendly_error(RuntimeError("tool_use_failed"))
    assert "logs/app.log" in friendly_error(RuntimeError("something odd"))


def test_retry_succeeds_after_temporary_failures(monkeypatch):
    monkeypatch.setattr("autonomous_rag.utils.time.sleep", lambda seconds: None)
    calls = {"count": 0}

    def flaky():
        calls["count"] += 1
        if calls["count"] < 3:
            raise RuntimeError("429 rate limit")
        return "ok"

    assert with_retry(flaky) == "ok"
    assert calls["count"] == 3


def test_retry_does_not_repeat_permanent_errors(monkeypatch):
    monkeypatch.setattr("autonomous_rag.utils.time.sleep", lambda seconds: None)
    calls = {"count": 0}

    def broken():
        calls["count"] += 1
        raise ValueError("bad input")

    with pytest.raises(ValueError):
        with_retry(broken)
    assert calls["count"] == 1


@pytest.mark.parametrize("message", [
    "Error code: 429 - tokens per day (TPD): Limit 200000, Used 199881",
    "Error code: 429 - requests per day (RPD) exhausted",
    "Error code: 429 - Request too large for model on output tokens per minute (OTPM): reduce max_tokens",
])
def test_non_recoverable_429_fails_fast_and_falls_back(monkeypatch, message):
    slept = []
    monkeypatch.setattr("autonomous_rag.utils.time.sleep", lambda s: slept.append(s))
    calls = {"count": 0}
    err = RuntimeError(message)

    def fail():
        calls["count"] += 1
        raise err

    assert not is_transient(err)
    assert should_fallback(err)
    with pytest.raises(RuntimeError):
        with_retry(fail)
    assert calls["count"] == 1
    assert slept == []


def test_role_candidates_have_token_caps_and_reasoning_efforts():
    ans = candidates("answer")[0]
    ver = candidates("verify")[0]
    rev = candidates("revise")[0]
    assert ans[1] is not None and ans[2] == "low"
    assert ver[1] is not None and ver[2] == "none"
    assert rev[1] is not None and rev[2] == "none"