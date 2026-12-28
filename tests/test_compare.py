from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from shadow_eval.cli import app
from shadow_eval.config import NormalizerConfig, Policy
from shadow_eval.models import Action, InputMetadata, Source, Thresholds
from shadow_eval.pipeline import RunResult, evaluate
from shadow_eval.report import build_payload

runner = CliRunner()


def _report(*, failing: bool, empty: bool = False) -> dict:
    def action(case_id: str, source: Source, value: str = "ok") -> Action:
        return Action(
            case_id=case_id, source=source, action_type="refund",
            target="order", fields={"amount": value},
        )

    human = [] if empty else [action("changed", Source.HUMAN, "10")]
    agent = [] if empty else [
        action("changed", Source.AGENT, "900" if failing else "10"),
        action("added" if failing else "removed", Source.AGENT, "10"),
    ]
    evaluation = evaluate(
        agent, human,
        policy=Policy(max_numeric={"refund": {"amount": 500}}),
        thresholds=Thresholds(
            min_cases=1, min_aligned_pairs=1, max_unsafe_rate_upper_bound=1,
            min_match_rate_lower_bound=0.1, max_missed_rate=1, max_extra_rate=1,
            max_uncompared_rate=1,
        ),
        normalizers=NormalizerConfig(),
        agent_metadata=InputMetadata(synthetic=True),
        human_metadata=InputMetadata(synthetic=True),
    )
    return build_payload(
        RunResult(evaluation=evaluation, agent_path="agent.jsonl", human_path="human.jsonl")
    )


def _write(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _compare(tmp_path: Path, base: dict, head: dict):
    return runner.invoke(app, [
        "compare", str(_write(tmp_path / "base.json", base)),
        str(_write(tmp_path / "head.json", head)),
    ])


@pytest.mark.parametrize(("reverse", "verdict", "match_delta", "labels", "added", "removed"), [
    (False, "PASS -> FAIL", "-100.00 pp", "identical -> unsafe", "added", "removed"),
    (True, "FAIL -> PASS", "+100.00 pp", "unsafe -> identical", "removed", "added"),
])
def test_compare_regression_and_improvement(
    tmp_path: Path, reverse: bool, verdict: str, match_delta: str, labels: str,
    added: str, removed: str,
) -> None:
    base, head = _report(failing=False), _report(failing=True)
    if reverse:
        base, head = head, base
    result = _compare(tmp_path, base, head)
    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    assert verdict in result.stdout
    assert match_delta in result.stdout
    for metric in ("Match", "Unsafe", "Missed", "Extra"):
        assert f"{metric} rate:" in result.stdout
    assert f'"changed": {labels}' in result.stdout
    assert f'Added cases (HEAD only):\n  "{added}"' in result.stdout
    assert f'Removed cases (BASE only):\n  "{removed}"' in result.stdout
    assert "wilson" in result.stdout and "rule_of_three" in result.stdout
    assert "case_bootstrap_percentile" in result.stdout


def test_compare_optional_statistics_and_undefined_rates(tmp_path: Path) -> None:
    base, head = _report(failing=False, empty=True), _report(failing=False)
    base["metadata"].pop("judge_statistics", None)
    base.pop("reviewer_baseline", None)
    head["metadata"]["judge_statistics"] = {
        "requests": 3, "retries": 1, "cache_hits": 0, "cache_misses": 2,
    }
    result = _compare(tmp_path, base, head)
    assert result.exit_code == 0, result.output
    assert "undefined (0/0)" in result.stdout
    assert "delta: unavailable" in result.stdout
    assert "requests: unavailable -> 3" in result.stdout
    assert "cache_hits: unavailable -> 0" in result.stdout
    reverse = _compare(tmp_path, head, base)
    assert reverse.exit_code == 0, reverse.output
    assert "requests: 3 -> unavailable (delta: unavailable)" in reverse.stdout
    base["metadata"]["judge_statistics"] = {
        "requests": 1, "retries": 0, "cache_hits": 2, "cache_misses": 1,
    }
    result = _compare(tmp_path, base, head)
    assert result.exit_code == 0, result.output
    assert "requests: 1 -> 3 (delta: +2)" in result.stdout
    assert "cache_hits: 2 -> 0 (delta: -2)" in result.stdout


def test_compare_is_deterministic_and_ignores_label_order(tmp_path: Path) -> None:
    base, head = _report(failing=False), _report(failing=False)
    base["cases"][0]["labels"] = ["identical", "missed"]
    head["cases"][0]["labels"] = ["missed", "identical"]
    head["cases"].reverse()
    result = _compare(tmp_path, base, head)
    assert result.exit_code == 0, result.output
    assert "Changed cases:\n  none" in result.stdout
    assert "Judge statistics: unavailable in both reports" in result.stdout
    assert result.stdout == _compare(tmp_path, base, head).stdout


@pytest.mark.parametrize("reverse", [False, True])
def test_compare_schema_mismatch(tmp_path: Path, reverse: bool) -> None:
    base, head = _report(failing=False), _report(failing=False)
    head["schema_version"] = "2.0"
    if reverse:
        base, head = head, base
    result = _compare(tmp_path, base, head)
    assert result.exit_code == 3, result.output
    assert result.stdout == ""
    assert "schema_version mismatch" in result.stderr
    assert "1.0" in result.stderr and "2.0" in result.stderr


@pytest.mark.parametrize(("change", "message"), [
    (lambda p: p.pop("schema_version"), "schema_version"),
    (lambda p: p.update(schema_version="3.0"), "schema_version"),
    (lambda p: p.pop("metrics"), "metrics"),
    (lambda p: p["metrics"]["match"].update(rate="0.5"), "metrics.match.rate"),
    (lambda p: p["metrics"]["match"].update(rate=float("nan")), "invalid JSON"),
    (lambda p: p["cases"].append(p["cases"][0]), "duplicate case_id"),
])
def test_invalid_report(tmp_path: Path, change, message: str) -> None:
    base, head = _report(failing=False), _report(failing=False)
    change(head)
    result = _compare(tmp_path, base, head)
    assert result.exit_code == 3, result.output
    assert result.stdout == ""
    assert "head.json" in result.stderr
    assert message in result.stderr


@pytest.mark.parametrize(("contents", "message"), [
    ("{not-json", "invalid JSON"),
    ("[]", "JSON object"),
    ('{"schema_version":"1.0","value":1e400}', "invalid JSON"),
    (None, "cannot read"),
])
def test_compare_bad_file(tmp_path: Path, contents: str | None, message: str) -> None:
    base = _write(tmp_path / "base.json", _report(failing=False))
    head = tmp_path / "head.json"
    if contents is not None:
        head.write_text(contents, encoding="utf-8")
    result = runner.invoke(app, ["compare", str(base), str(head)])
    assert result.exit_code == 3
    assert result.stdout == ""
    assert "head.json" in result.stderr and message in result.stderr


def test_compare_same_unsupported_schema_version(tmp_path: Path) -> None:
    payload = _report(failing=False)
    payload["schema_version"] = "2.0"
    result = _compare(tmp_path, payload, payload)
    assert result.exit_code == 3
    assert "unsupported schema_version '2.0'" in result.stderr


def test_compare_reviewer_baseline_is_optional(tmp_path: Path) -> None:
    base, head = _report(failing=False), _report(failing=True)
    base["reviewer_baseline"] = {"reviewers": [], "pairs": []}
    assert "reviewer_baseline" not in head
    result = _compare(tmp_path, base, head)
    assert result.exit_code == 0, result.output
