import json
import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

from shadow_eval.cli import app

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "convert_log"


def test_convert_sample_log(tmp_path: Path) -> None:
    output = tmp_path / "agent.jsonl"
    subprocess.run(
        [sys.executable, EXAMPLE / "convert.py", EXAMPLE / "proposals.json", output], check=True
    )
    result = CliRunner().invoke(app, ["validate", str(output), "--source", "agent", "--json"])
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output)
    assert summary["synthetic"] is True
    assert summary["actions"] == summary["cases"] == 2
    _, refund, reply = map(json.loads, output.read_text(encoding="utf-8").splitlines())
    assert refund["target"] == "order-77"
    assert refund["fields"]["amount"] == "12.00"
    assert refund["timestamp"] == "2026-01-05T09:00:00Z"
    assert reply["fields"]["draft"] is True
    assert "timestamp" not in reply


def test_missing_case_names_the_proposal(tmp_path: Path) -> None:
    log = tmp_path / "input.json"
    log.write_text('{"proposals": [{"tool": "reply", "resource": "ticket"}]}', encoding="utf-8")
    output = tmp_path / "agent.jsonl"
    result = subprocess.run(
        [sys.executable, EXAMPLE / "convert.py", log, output], capture_output=True, text=True
    )
    assert result.returncode == 1
    assert result.stderr.strip() == 'proposal 1 is missing "case"'
    assert not output.exists()


def test_existing_output_stays_intact(tmp_path: Path) -> None:
    output = tmp_path / "agent.jsonl"
    output.write_text("original", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, EXAMPLE / "convert.py", EXAMPLE / "proposals.json", output],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert result.stderr.strip() == (
        "output already exists. Choose a new path, or delete the file first."
    )
    assert output.read_text(encoding="utf-8") == "original"
