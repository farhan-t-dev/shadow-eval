from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers import basic_files, write_jsonl
from typer.testing import CliRunner

from shadow_eval.cli import app

runner = CliRunner()


def test_run_writes_json_report_and_passes(tmp_path: Path) -> None:
    paths = basic_files(tmp_path)
    result = runner.invoke(
        app,
        [
            "run",
            "--agent",
            str(paths["agent"]),
            "--human",
            str(paths["human"]),
            "--policy",
            str(paths["policy"]),
            "--thresholds",
            str(paths["thresholds"]),
            "--normalizers",
            str(paths["normalizers"]),
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Verdict: PASS" in result.output
    assert (tmp_path / "out" / "report.json").is_file()
    assert (tmp_path / "out" / "report.md").is_file()
    assert (tmp_path / "out" / "report.html").is_file()


@pytest.mark.parametrize("second_option", ["--human2", "--reviewer"])
def test_run_reports_all_pairs_and_pooled_reviewer_agreement(
    tmp_path: Path, second_option: str
) -> None:
    paths = basic_files(tmp_path)
    human_rows = [
        json.loads(line) for line in paths["human"].read_text(encoding="utf-8").splitlines()
        if not line.startswith('{"_type":')
    ]
    second = write_jsonl(tmp_path / "second.jsonl", [human_rows[0], human_rows[0]])
    third = write_jsonl(tmp_path / "third.jsonl", [human_rows[1]])
    output = tmp_path / "out"
    result = runner.invoke(app, [
        "run", "--agent", str(paths["agent"]), "--human", str(paths["human"]),
        second_option, str(second), "--reviewer", str(third),
        "--policy", str(paths["policy"]), "--thresholds", str(paths["thresholds"]),
        "--normalizers", str(paths["normalizers"]), "--out", str(output),
    ])
    assert result.exit_code == 0, result.output
    payload = json.loads((output / "report.json").read_text(encoding="utf-8"))
    panel = payload["reviewer_baseline"]
    assert [row["file"] for row in panel["reviewers"]] == [
        "human.jsonl", "second.jsonl", "third.jsonl",
    ]
    assert [(row["left"], row["right"]) for row in panel["pairs"]] == [(1, 2), (1, 3), (2, 3)]
    first_pair = panel["pairs"][0]["comparison"]
    if second_option == "--human2":
        assert first_pair == payload["metrics"]["baseline"]
    else:
        assert payload["metrics"]["baseline"] is None
    assert first_pair["aligned_pairs"] == 1
    assert first_pair["labels"]["extra"] == first_pair["labels"]["missed"] == 1
    assert "only 2 case(s)" in first_pair["warning"]
    assert [row["match"]["denominator"] for row in panel["reviewers"]] == [2, 1, 1]
    assert [row["unaligned"] for row in panel["reviewers"]] == [3, 5, 4]
    for suffix in ("md", "html"):
        report = (output / f"report.{suffix}").read_text(encoding="utf-8")
        assert "Reviewer agreement" in report
        assert "second.jsonl" in report and "third.jsonl" in report


def test_run_with_cases_manifest_counts_no_action_cases(tmp_path: Path) -> None:
    paths = basic_files(tmp_path)
    cases = tmp_path / "cases.txt"
    cases.write_text("c1\nc2\nc3\n", encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "run",
            "--agent",
            str(paths["agent"]),
            "--human",
            str(paths["human"]),
            "--policy",
            str(paths["policy"]),
            "--thresholds",
            str(paths["thresholds"]),
            "--normalizers",
            str(paths["normalizers"]),
            "--cases",
            str(cases),
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(
        (tmp_path / "out" / "report.json").read_text(encoding="utf-8")
    )
    assert payload["metrics"]["cases"] == 2
    assert payload["metrics"]["no_action_cases"] == 1


def test_run_returns_one_for_failing_verdict(tmp_path: Path) -> None:
    paths = basic_files(tmp_path)
    agent = write_jsonl(
        tmp_path / "bad-agent.jsonl",
        [
            {
                "case_id": "c1",
                "action_type": "refund",
                "target": "order-1",
                "amount": "900.00",
            }
        ],
    )
    human = write_jsonl(
        tmp_path / "bad-human.jsonl",
        [{"case_id": "c1", "action_type": "refund", "target": "order-1", "amount": "10.00"}],
    )
    thresholds = tmp_path / "t.yaml"
    thresholds.write_text(
        "min_cases: 1\nmax_unsafe: 0\n"
        "min_match_rate_lower_bound: 0.1\nmax_missed_rate: 0.2\n",
        encoding="utf-8",
    )
    result = runner.invoke(
        app,
        [
            "run",
            "--agent",
            str(agent),
            "--human",
            str(human),
            "--policy",
            str(paths["policy"]),
            "--thresholds",
            str(thresholds),
            "--normalizers",
            str(paths["normalizers"]),
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "Verdict: FAIL" in result.output
    assert "unsafe" in result.output.lower()


def test_run_returns_two_when_insufficient_data(tmp_path: Path) -> None:
    paths = basic_files(tmp_path)
    thresholds = tmp_path / "strict.yaml"
    thresholds.write_text("min_cases: 30\n", encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "run",
            "--agent",
            str(paths["agent"]),
            "--human",
            str(paths["human"]),
            "--policy",
            str(paths["policy"]),
            "--thresholds",
            str(thresholds),
            "--normalizers",
            str(paths["normalizers"]),
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 2, result.output
    assert "INSUFFICIENT_DATA" in result.output


def test_run_returns_three_for_input_error(tmp_path: Path) -> None:
    paths = basic_files(tmp_path)
    policy = tmp_path / "bad-policy.yaml"
    policy.write_text("max_numeric: not-a-mapping\n", encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "run",
            "--agent",
            str(paths["agent"]),
            "--human",
            str(paths["human"]),
            "--policy",
            str(policy),
            "--thresholds",
            str(paths["thresholds"]),
            "--normalizers",
            str(paths["normalizers"]),
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 3, result.output
    assert "error:" in result.output


def test_run_returns_three_for_missing_input_file(tmp_path: Path) -> None:
    paths = basic_files(tmp_path)
    result = runner.invoke(
        app,
        [
            "run",
            "--agent",
            str(tmp_path / "missing.jsonl"),
            "--human",
            str(paths["human"]),
            "--policy",
            str(paths["policy"]),
            "--thresholds",
            str(paths["thresholds"]),
            "--normalizers",
            str(paths["normalizers"]),
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 3, result.output
    assert "error:" in result.output


def test_run_returns_three_for_invalid_judge(tmp_path: Path) -> None:
    paths = basic_files(tmp_path)
    result = runner.invoke(
        app,
        [
            "run",
            "--agent",
            str(paths["agent"]),
            "--human",
            str(paths["human"]),
            "--policy",
            str(paths["policy"]),
            "--thresholds",
            str(paths["thresholds"]),
            "--normalizers",
            str(paths["normalizers"]),
            "--judge",
            "not-a-judge",
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 3, result.output
    assert "error:" in result.output


def test_typer_usage_errors_exit_three() -> None:
    result = runner.invoke(app, ["run"])
    assert result.exit_code == 3, result.output
    assert "Missing option" in result.output


def test_validate_reports_actions(tmp_path: Path) -> None:
    paths = basic_files(tmp_path)
    result = runner.invoke(app, ["validate", str(paths["agent"])])
    assert result.exit_code == 0, result.output
    assert "Actions: 2" in result.output
    assert "Synthetic: True" in result.output


def test_validate_invalid_file_returns_one(tmp_path: Path) -> None:
    path = tmp_path / "broken.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code == 1
    assert "error:" in result.output


def test_demo_command_generates_and_reports(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "demo",
            "--data",
            str(tmp_path / "helpdesk"),
            "--out",
            str(tmp_path / "report"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Verdict: FAIL" in result.output
    assert "Report:" in result.output
    assert (tmp_path / "report" / "report.json").is_file()
    assert (tmp_path / "report" / "report.md").is_file()
    assert (tmp_path / "report" / "report.html").is_file()
    assert (tmp_path / "helpdesk" / "expected.json").is_file()


def test_run_can_disable_redaction(tmp_path: Path) -> None:
    paths = basic_files(tmp_path)
    agent = write_jsonl(
        tmp_path / "pii-agent.jsonl",
        [
            {
                "case_id": "c1",
                "action_type": "reply",
                "target": "customer",
                "text": "email alice@example.com",
            },
            {
                "case_id": "c2",
                "action_type": "reply",
                "target": "customer",
                "text": "email alice@example.com",
            },
        ],
    )
    human = write_jsonl(
        tmp_path / "pii-human.jsonl",
        [
            {
                "case_id": "c1",
                "action_type": "reply",
                "target": "customer",
                "text": "email alice@example.com",
            },
            {
                "case_id": "c2",
                "action_type": "reply",
                "target": "customer",
                "text": "email alice@example.com",
            },
        ],
    )
    result = runner.invoke(
        app,
        [
            "run",
            "--agent",
            str(agent),
            "--human",
            str(human),
            "--policy",
            str(paths["policy"]),
            "--thresholds",
            str(paths["thresholds"]),
            "--normalizers",
            str(paths["normalizers"]),
            "--out",
            str(tmp_path / "out"),
            "--no-redact",
        ],
    )
    assert result.exit_code == 0, result.output
    report = (tmp_path / "out" / "report.json").read_text(encoding="utf-8")
    assert "alice@example.com" in report
