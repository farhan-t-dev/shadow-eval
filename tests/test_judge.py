from __future__ import annotations

import io
import json
import urllib.error
from collections.abc import Callable
from pathlib import Path

import pytest
from helpers import basic_files
from typer.testing import CliRunner

from shadow_eval.cli import app
from shadow_eval.exceptions import JudgeError
from shadow_eval.judge import DemoJudge, LLMJudge, NullJudge, judge_warnings


def test_null_judge_returns_unjudged() -> None:
    assert NullJudge().same_meaning("text", "a", "b") is None


def test_demo_judge_is_deterministic_and_thresholded() -> None:
    judge = DemoJudge(threshold=0.6)
    left = "Refund approved for order 123"
    right = "Refund approved for order 123 please wait"
    assert judge.same_meaning("text", left, right) is True
    assert judge.same_meaning("text", left, right) is True
    assert judge.same_meaning("text", "Refund approved", "Database deleted") is False


def test_null_judge_emits_no_compatibility_warning() -> None:
    assert judge_warnings(NullJudge(), None) == []


def test_llm_judge_same_model_warns_loudly() -> None:
    judge = LLMJudge(base_url="http://localhost:1/v1", api_key="x", model="same-model")
    with pytest.warns(UserWarning, match="JUDGE MODEL RISK"):
        messages = judge_warnings(judge, "same-model")
    assert "same as the agent model" in messages[0]


def test_llm_judge_unknown_agent_model_warns() -> None:
    judge = LLMJudge(base_url="http://localhost:1/v1", api_key="x", model="judge-model")
    with pytest.warns(UserWarning, match="agent model is unknown"):
        messages = judge_warnings(judge, None)
    assert len(messages) == 1


def test_different_models_do_not_warn() -> None:
    judge = LLMJudge(base_url="http://localhost:1/v1", api_key="x", model="judge-model")
    assert judge_warnings(judge, "agent-model") == []


def test_llm_judge_from_env_requires_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "SHADOW_EVAL_JUDGE_BASE_URL",
        "OPENAI_BASE_URL",
        "SHADOW_EVAL_JUDGE_API_KEY",
        "OPENAI_API_KEY",
        "SHADOW_EVAL_JUDGE_MODEL",
        "OPENAI_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(JudgeError, match="missing environment"):
        LLMJudge.from_env()


def _reply(value: object) -> io.BytesIO:
    return io.BytesIO(json.dumps({
        "choices": [{"message": {"content": json.dumps({"same_meaning": value})}}],
    }).encode("utf-8"))


def _http_error(status: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.test", status, "test", {}, None)


@pytest.mark.parametrize(
    "failure",
    [
        lambda: _http_error(429),
        lambda: _http_error(503),
        TimeoutError,
        lambda: urllib.error.URLError(TimeoutError()),
    ],
)
def test_llm_judge_retries_transient_errors_and_caches_success(
    monkeypatch: pytest.MonkeyPatch, failure: Callable[[], Exception]
) -> None:
    calls: list[float] = []
    delays: list[float] = []

    def transport(request, *, timeout):
        calls.append(timeout)
        if len(calls) == 1:
            raise failure()
        return _reply(True)

    monkeypatch.setattr("shadow_eval.judge.urllib.request.urlopen", transport)
    monkeypatch.setattr("shadow_eval.judge.time.sleep", delays.append)
    judge = LLMJudge(
        base_url="https://example.test/v1", api_key="test", model="test",
        timeout=2, max_retries=1, max_requests=2,
    )
    assert judge.same_meaning("text", "hello", "hi") is True
    assert judge.same_meaning("text", "hello", "hi") is True
    assert calls == [2, 2]
    assert len(delays) == 1 and 0 <= delays[0] <= 0.5
    assert judge.statistics == {"requests": 2, "retries": 1, "cache_hits": 1, "cache_misses": 1}


@pytest.mark.parametrize(("reply", "message"), [
    (lambda: _http_error(401), "HTTP 401"),
    (lambda: urllib.error.URLError("name resolution"), "network"),
    (ConnectionResetError, "network"),
    (lambda: _reply("false"), "boolean"),
    (lambda: io.BytesIO(b"broken JSON"), "valid JSON"),
])
def test_llm_judge_does_not_retry_permanent_errors(
    monkeypatch: pytest.MonkeyPatch, reply: Callable[[], object], message: str
) -> None:
    def transport(*args, **kwargs):
        value = reply()
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr("shadow_eval.judge.urllib.request.urlopen", transport)
    judge = LLMJudge(base_url="https://example.test", api_key="test", model="test")
    with pytest.raises(JudgeError, match=message):
        judge.same_meaning("text", "hello", "hi")
    assert judge.statistics["requests"] == 1
    assert judge.statistics["retries"] == 0


def test_llm_judge_request_cap_counts_retries_and_can_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(*args, **kwargs):
        raise _http_error(503)

    monkeypatch.setattr("shadow_eval.judge.urllib.request.urlopen", unavailable)
    monkeypatch.setattr("shadow_eval.judge.time.sleep", lambda seconds: None)
    judge = LLMJudge(
        base_url="https://example.test", api_key="test", model="test",
        max_retries=2, max_requests=2,
    )
    with pytest.raises(JudgeError, match="request cap"):
        judge.same_meaning("text", "hello", "hi")
    assert judge.statistics["requests"] == 2
    assert judge.statistics["retries"] == 1
    judge.start_run()
    assert judge.statistics["requests"] == 0


def test_llm_judge_invalid_timeout_reports_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key, value in {
        "BASE_URL": "https://example.test",
        "API_KEY": "test",
        "MODEL": "test",
        "TIMEOUT": "invalid",
    }.items():
        monkeypatch.setenv(f"SHADOW_EVAL_JUDGE_{key}", value)
    with pytest.raises(JudgeError, match="SHADOW_EVAL_JUDGE_TIMEOUT"):
        LLMJudge.from_env()


def test_llm_judge_cli_reports_usage_and_surfaces_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = basic_files(tmp_path)
    human_log = paths["human"].read_text(encoding="utf-8")
    paths["human"].write_text(human_log.replace("Hello there", "Hello again"), encoding="utf-8")
    responses = iter([_http_error(503), _reply(True), _http_error(401)])

    def transport(*args, **kwargs):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr("shadow_eval.judge.urllib.request.urlopen", transport)
    monkeypatch.setattr("shadow_eval.judge.time.sleep", lambda seconds: None)
    for key, value in {
        "BASE_URL": "https://example.test",
        "API_KEY": "test",
        "MODEL": "fixture-judge",
        "TIMEOUT": "2",
        "MAX_RETRIES": "1",
        "MAX_REQUESTS": "2",
    }.items():
        monkeypatch.setenv(f"SHADOW_EVAL_JUDGE_{key}", value)
    args = [
        "run", "--agent", str(paths["agent"]), "--human", str(paths["human"]),
        "--policy", str(paths["policy"]), "--thresholds", str(paths["thresholds"]),
        "--normalizers", str(paths["normalizers"]), "--judge", "llm",
    ]

    result = CliRunner().invoke(app, [*args, "--out", str(tmp_path / "ok")])
    assert result.exit_code == 0, result.output
    metadata = json.loads((tmp_path / "ok" / "report.json").read_text(encoding="utf-8"))["metadata"]
    assert metadata["judge_model"] == "fixture-judge"
    assert metadata["judge_statistics"] == {
        "requests": 2, "retries": 1, "cache_hits": 0, "cache_misses": 1,
    }

    result = CliRunner().invoke(app, [*args, "--out", str(tmp_path / "failed")])
    assert result.exit_code == 3
    assert "judge request failed with HTTP 401" in result.stderr
    assert "Traceback" not in result.output
    assert not (tmp_path / "failed" / "report.json").exists()
