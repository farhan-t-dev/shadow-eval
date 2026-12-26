import json
import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

from shadow_eval.cli import app


def test_convert_sample_log(tmp_path: Path) -> None:
    example = Path(__file__).resolve().parents[1] / "examples" / "convert_log"
    output = tmp_path / "agent.jsonl"
    subprocess.run(
        [sys.executable, example / "convert.py", example / "proposals.json", output], check=True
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
