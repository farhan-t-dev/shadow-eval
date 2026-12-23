from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers import basic_files, write_jsonl
from typer.testing import CliRunner

from shadow_eval import __version__
from shadow_eval.cli import app
from shadow_eval.exceptions import ExperimentalWarning

runner = CliRunner()


def test_version_reports_the_package_version() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0, result.output
    assert result.output == f"{__version__}\n"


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
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert report["metrics"]["missed"]["method"] == "wilson"
    assert report["metrics"]["missed_bootstrap"]["method"] == "case_bootstrap_percentile"
    assert report["metrics"]["extra_bootstrap"]["method"] == "case_bootstrap_percentile"
    for suffix in ("md", "html"):
        assert "case bootstrap" in (
            tmp_path / "out" / f"report.{suffix}"
        ).read_text(encoding="utf-8")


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
        if suffix == "html":
            assert 'aria-labelledby="reviewer-agreement-heading"' in report
            assert 'aria-label="Reviewer pair agreement"' in report


def test_run_rejects_duplicate_reviewer_inputs(tmp_path: Path) -> None:
    paths = basic_files(tmp_path)
    second = write_jsonl(tmp_path / "second.jsonl", [])
    base = [
        "run",
        "--agent", str(paths["agent"]),
        "--human", str(paths["human"]),
        "--policy", str(paths["policy"]),
        "--thresholds", str(paths["thresholds"]),
        "--normalizers", str(paths["normalizers"]),
        "--out", str(tmp_path / "out"),
    ]
    cases = [
        ["--reviewer", str(paths["human"])],
        ["--reviewer", str(second), "--reviewer", str(second)],
        ["--human2", str(second), "--reviewer", str(second)],
    ]
    for extra in cases:
        result = runner.invoke(app, [*base, *extra])
        assert result.exit_code == 3, result.output
        assert "duplicate reviewer input" in result.stderr


def test_reviewer_with_zero_aligned_pairs_has_undefined_rate(tmp_path: Path) -> None:
    paths = basic_files(tmp_path)
    isolated = write_jsonl(
        tmp_path / "isolated.jsonl",
        [{
            "case_id": "c3",
            "action_type": "reply",
            "target": "customer",
            "text": "Unmatched case",
        }],
    )
    output = tmp_path / "out"
    result = runner.invoke(app, [
        "run", "--agent", str(paths["agent"]), "--human", str(paths["human"]),
        "--reviewer", str(isolated),
        "--policy", str(paths["policy"]), "--thresholds", str(paths["thresholds"]),
        "--normalizers", str(paths["normalizers"]), "--out", str(output),
    ])
    assert result.exit_code == 0, result.output
    payload = json.loads((output / "report.json").read_text(encoding="utf-8"))
    isolated_row = payload["reviewer_baseline"]["reviewers"][-1]
    assert isolated_row["match"]["denominator"] == 0
    assert isolated_row["match"]["count"] == 0
    assert isolated_row["match"]["rate"] is None
    assert isolated_row["unaligned"] > 0
    assert "undefined" in (output / "report.md").read_text(encoding="utf-8")
    assert "0/0" in (output / "report.html").read_text(encoding="utf-8")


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


def test_validate_json_reports_counts_and_metadata(tmp_path: Path) -> None:
    paths = basic_files(tmp_path)
    result = runner.invoke(app, ["validate", str(paths["agent"]), "--json"], color=True)
    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    assert json.loads(result.stdout) == {
        "file": str(paths["agent"]),
        "actions": 2,
        "cases": 2,
        "synthetic": True,
        "agent_model": "agent-v1",
        "notes": ["read 1 metadata line(s) from agent.jsonl"],
    }


def test_validate_json_keeps_parse_errors_on_stderr(tmp_path: Path) -> None:
    path = tmp_path / "broken.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    result = runner.invoke(app, ["validate", str(path), "--json"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "broken.jsonl:1: invalid JSON" in result.stderr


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


def _reviewer_cli_args(tmp_path: Path, config: Path) -> list[str]:
    paths = basic_files(tmp_path)
    return [
        "run", "--agent", str(paths["agent"]), "--human", str(paths["human"]),
        "--policy", str(paths["policy"]), "--thresholds", str(paths["thresholds"]),
        "--normalizers", str(paths["normalizers"]), "--out", str(tmp_path / "out"),
        "--reviewer-config", str(config), "--baseline-format", "jsonl",
    ]


def test_reviewer_config_mixes_mapped_csv_and_jsonl(tmp_path: Path) -> None:
    config_dir = tmp_path / "panel"
    config_dir.mkdir()
    (config_dir / "mapped.csv").write_text(
        "ticket,action,entity,timestamp,amount,text\n"
        "c1,refund,order-1,2026-01-01T00:00:00Z,10.00,Refund approved\n",
        encoding="utf-8",
    )
    (config_dir / "columns.yaml").write_text(
        "case_id: ticket\naction_type: action\ntarget: entity\n", encoding="utf-8"
    )
    write_jsonl(config_dir / "isolated.jsonl", [
        {"case_id": "c3", "action_type": "reply", "target": "customer"}
    ])
    write_jsonl(config_dir / "nested.jsonl", [{
        "case_id": "c2", "action_type": "reply", "target": "customer",
        "message": {"body": "Hello there"},
    }])
    (config_dir / "fields.yaml").write_text(
        "fields:\n  text: message.body\n", encoding="utf-8"
    )
    config = config_dir / "reviewers.yaml"
    config.write_text(
        "reviewers:\n"
        "  - {path: mapped.csv, format: csv, csv_map: columns.yaml}\n"
        "  - {path: isolated.jsonl, format: jsonl}\n"
        "  - {path: nested.jsonl, format: jsonl, field_map: fields.yaml}\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, _reviewer_cli_args(tmp_path, config))
    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    reviewers = report["reviewer_baseline"]["reviewers"]
    assert [row["file"] for row in reviewers] == [
        "human.jsonl", "mapped.csv", "isolated.jsonl", "nested.jsonl"
    ]
    assert reviewers[1]["match"]["denominator"] == 1
    assert reviewers[2]["match"]["rate"] is None
    assert reviewers[3]["match"]["count"] == 1


@pytest.mark.parametrize(("content", "message"), [
    ("reviewers: [", "reviewers.yaml"),
    ("reviewers: [{path: x.csv}]", "format"),
    ("reviewers: [{path: x.csv, format: yaml}]", "format"),
    ("reviewers: [{path: x.jsonl, format: jsonl, csv_map: m.yaml}]", "csv_map"),
    ("reviewers: [{path: human.jsonl, format: jsonl}]", "duplicate reviewer input"),
    ("reviewers: [{path: missing.csv, format: csv}]", "missing.csv"),
])
def test_invalid_reviewer_config_names_the_problem(
    tmp_path: Path, content: str, message: str
) -> None:
    config = tmp_path / "reviewers.yaml"
    config.write_text(content, encoding="utf-8")
    result = runner.invoke(app, _reviewer_cli_args(tmp_path, config))
    assert result.exit_code == 3, result.output
    assert message in result.stderr
    assert not (tmp_path / "out" / "report.json").exists()

def test_reviewer_config_loads_foreguard_with_absolute_path(tmp_path: Path) -> None:
    config_dir = tmp_path / "panel"
    config_dir.mkdir()
    ledger = write_jsonl(tmp_path / "ledger.jsonl", [
        {"ticket": "c2", "op": "reply", "queue": "customer", "message": "Hello there"},
    ])
    (config_dir / "case-map.yaml").write_text(
        "case_id: ticket\naction_type: op\ntarget: queue\nfields:\n  text: message\n",
        encoding="utf-8",
    )
    config = config_dir / "reviewers.yaml"
    config.write_text(
        f"reviewers:\n  - path: {json.dumps(str(ledger))}\n"
        "    format: foreguard\n    case_map: case-map.yaml\n",
        encoding="utf-8",
    )
    with pytest.warns(ExperimentalWarning):
        result = runner.invoke(app, _reviewer_cli_args(tmp_path, config))
    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    reviewers = report["reviewer_baseline"]["reviewers"]
    assert [row["file"] for row in reviewers] == ["human.jsonl", "ledger.jsonl"]
    assert reviewers[1]["match"]["denominator"] == 1
    assert reviewers[1]["match"]["count"] == 1


def test_reviewer_config_error_does_not_repeat_input_path(tmp_path: Path) -> None:
    log = tmp_path / "broken.jsonl"
    log.write_text("{not-json}\n", encoding="utf-8")
    config = tmp_path / "reviewers.yaml"
    config.write_text(
        "reviewers: [{path: broken.jsonl, format: jsonl}]", encoding="utf-8"
    )
    result = runner.invoke(app, _reviewer_cli_args(tmp_path, config))
    assert result.exit_code == 3, result.output
    assert result.stderr.count(str(log)) == 1
    assert "invalid JSON" in result.stderr
    assert not (tmp_path / "out" / "report.json").exists()


def test_reviewer_config_error_preserves_mapping_context(tmp_path: Path) -> None:
    log = write_jsonl(tmp_path / "reviewer.jsonl", [])
    mapping = tmp_path / "bad-map.yaml"
    mapping.write_text("[]\n", encoding="utf-8")
    config = tmp_path / "reviewers.yaml"
    config.write_text(
        "reviewers: [{path: reviewer.jsonl, format: jsonl, field_map: bad-map.yaml}]",
        encoding="utf-8",
    )
    result = runner.invoke(app, _reviewer_cli_args(tmp_path, config))
    assert result.exit_code == 3, result.output
    assert result.stderr.count(str(log)) == 1
    assert result.stderr.count(str(mapping)) == 1
    assert "must contain a 'fields' mapping" in result.stderr
    assert not (tmp_path / "out" / "report.json").exists()
