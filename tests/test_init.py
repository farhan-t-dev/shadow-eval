from pathlib import Path

import pytest
from typer.testing import CliRunner

from shadow_eval.cli import app

runner = CliRunner()
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "helpdesk_csv"


def test_init_configs_work_with_helpdesk_logs(tmp_path: Path) -> None:
    config = tmp_path / "new" / "configs"
    result = runner.invoke(app, ["init", str(config)])
    assert result.exit_code == 0, result.output
    paths = sorted(config.iterdir())
    assert [p.name for p in paths] == ["normalizers.yaml", "policy.yaml", "thresholds.yaml"]
    assert all("#" in p.read_text(encoding="utf-8") for p in paths)

    out = tmp_path / "report"
    result = runner.invoke(
        app,
        [
            "run",
            "--agent",
            str(EXAMPLE / "agent.jsonl"),
            "--human",
            str(EXAMPLE / "human.csv"),
            "--human-format",
            "csv",
            "--human-csv-map",
            str(EXAMPLE / "csv_map.yaml"),
            "--policy",
            str(config / "policy.yaml"),
            "--thresholds",
            str(config / "thresholds.yaml"),
            "--normalizers",
            str(config / "normalizers.yaml"),
            "--out",
            str(out),
        ],
    )
    # Six cases cannot meet the default minimum of 30.
    assert result.exit_code == 2, result.output
    assert "INSUFFICIENT_DATA" in result.output
    assert (out / "report.json").is_file()


def test_init_checks_all_conflicts_before_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    for name in ("thresholds.yaml", "normalizers.yaml", "notes.txt"):
        Path(name).write_text("keep", encoding="utf-8")

    result = runner.invoke(app, ["init"])
    assert result.exit_code == 3
    assert "thresholds.yaml" in result.output and "normalizers.yaml" in result.output
    assert not Path("policy.yaml").exists()
    assert all(p.read_text(encoding="utf-8") == "keep" for p in tmp_path.iterdir())

    result = runner.invoke(app, ["init", "--force"])
    assert result.exit_code == 0, result.output
    assert Path("policy.yaml").is_file()
    for name in ("thresholds.yaml", "normalizers.yaml"):
        assert Path(name).read_text(encoding="utf-8") != "keep"
    assert Path("notes.txt").read_text(encoding="utf-8") == "keep"


def test_force_rejects_directory_before_writing(tmp_path: Path) -> None:
    (tmp_path / "normalizers.yaml").mkdir()
    result = runner.invoke(app, ["init", str(tmp_path), "--force"])
    assert result.exit_code == 3
    assert "normalizers.yaml" in result.output
    assert not (tmp_path / "policy.yaml").exists()
