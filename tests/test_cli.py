from __future__ import annotations

import json
from pathlib import Path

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


def test_jsonl_field_maps_work_for_both_cli_inputs_and_validate(tmp_path: Path) -> None:
    paths = basic_files(tmp_path)
    maps = {}
    for side, container in (("agent", "payload"), ("human", "message")):
        records = [
            json.loads(line) for line in paths[side].read_text(encoding="utf-8").splitlines()
        ]
        for record in records:
            if "text" in record:
                record[container] = {"body": record.pop("text")}
        write_jsonl(paths[side], records)
        maps[side] = tmp_path / f"{side}-map.yaml"
        maps[side].write_text(f"fields:\n  text: {container}.body\n", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "run",
            "--agent", str(paths["agent"]),
            "--human", str(paths["human"]),
            "--agent-field-map", str(maps["agent"]),
            "--human-field-map", str(maps["human"]),
            "--policy", str(paths["policy"]),
            "--thresholds", str(paths["thresholds"]),
            "--normalizers", str(paths["normalizers"]),
            "--out", str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert payload["metrics"]["match"]["rate"] == 1

    result = runner.invoke(
        app, ["validate", str(paths["human"]), "--field-map", str(maps["agent"])]
    )
    assert result.exit_code == 1, result.output
    assert "human.jsonl:2: missing mapped path 'payload.body'" in result.output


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
