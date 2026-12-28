"""Command-line interface."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path
from typing import Annotated

import typer
from typer._click.exceptions import UsageError
from typer.core import TyperGroup

from shadow_eval import __version__
from shadow_eval.adapters import load_input
from shadow_eval.compare import compare_reports
from shadow_eval.config import load_reviewer_config
from shadow_eval.demo import run_demo
from shadow_eval.exceptions import ConfigError, ShadowEvalError
from shadow_eval.judge import DemoJudge, LLMJudge, NullJudge
from shadow_eval.models import Source
from shadow_eval.pipeline import run_files
from shadow_eval.report import write_reports


class _ExitCodeGroup(TyperGroup):
    """Map Typer/Click usage errors to exit code 3 (input/config error)."""

    def make_context(self, *args, **kwargs):
        try:
            return super().make_context(*args, **kwargs)
        except UsageError as exc:
            exc.exit_code = 3
            raise

    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except UsageError as exc:
            exc.exit_code = 3
            raise


app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    cls=_ExitCodeGroup,
    help="Compare agent proposals with human actions on the same cases.",
)


def _show_version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def _main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_show_version,
            is_eager=True,
            help="Show the installed version and exit.",
        ),
    ] = False,
) -> None:
    """Apply options shared by all commands."""


@app.command()
def init(
    directory: Annotated[Path, typer.Argument(metavar="DIR")] = Path("."),
    force: bool = typer.Option(False, "--force", help="Replace existing configuration files."),
) -> None:
    """Write starter policy, thresholds and normalizers to DIR."""
    names = ("policy.yaml", "thresholds.yaml", "normalizers.yaml")
    targets = [directory / name for name in names]
    try:
        directory.mkdir(parents=True, exist_ok=True)
        conflicts = [
            path.name
            for path in targets
            if path.is_symlink() or (path.exists() and (not force or not path.is_file()))
        ]
        if conflicts:
            paths = ", ".join(conflicts)
            hint = "" if force else " Use --force to replace regular files."
            typer.echo(f"Cannot overwrite {paths}.{hint}", err=True)
            raise typer.Exit(3)

        templates = files("shadow_eval").joinpath("templates")
        for path in targets:
            content = templates.joinpath(path.name).read_text(encoding="utf-8")
            with path.open("w" if force else "x", encoding="utf-8") as stream:
                stream.write(content)
            typer.echo(f"Wrote {path}")
    except OSError as exc:
        typer.echo(f"Cannot write configuration: {exc}", err=True)
        raise typer.Exit(3) from exc


def _judge(name: str) -> NullJudge | LLMJudge | DemoJudge:
    if name == "null":
        return NullJudge()
    if name == "demo":
        return DemoJudge()
    if name == "llm":
        return LLMJudge.from_env()
    raise ConfigError("judge must be one of: null, demo, llm")


def _print_verdict(result) -> None:
    evaluation = result.evaluation
    verdict = evaluation.verdict
    metrics = evaluation.metrics
    typer.echo(f"Verdict: {verdict.verdict.value} (exit {verdict.exit_code})")
    typer.echo(
        f"Cases with actions: {metrics.cases} | no-action cases: "
        f"{metrics.no_action_cases} | aligned pairs: {metrics.aligned_pairs} | "
        f"agent actions: {metrics.agent_actions} | human actions: {metrics.human_actions}"
    )
    if metrics.match.rate is not None and metrics.match.lower is not None:
        typer.echo(
            f"Match rate: {metrics.match.rate:.1%} "
            f"(95% Wilson {metrics.match.lower:.1%}..{metrics.match.upper:.1%})"
        )
    upper = (
        f"{metrics.unsafe.upper:.1%}" if metrics.unsafe.upper is not None else "undefined"
    )
    typer.echo(
        f"Unsafe: {metrics.unsafe.count} ({metrics.unsafe.method} upper {upper})"
    )
    typer.echo(
        f"Missed: {metrics.missed.count}/{metrics.human_actions} | "
        f"Extra: {metrics.extra.count}/{metrics.agent_actions}"
    )
    for warning in evaluation.warnings:
        typer.echo(f"Warning: {warning}", err=True)
    if verdict.reasons:
        typer.echo("Reasons:")
        for reason in verdict.reasons:
            typer.echo(f"  - {reason}")


@app.command()
def run(
    agent: Path = typer.Option(..., "--agent", help="Agent JSONL"),
    human: Path = typer.Option(..., "--human", help="Human log"),
    policy: Path = typer.Option(..., "--policy", help="Policy YAML"),
    thresholds: Path = typer.Option(..., "--thresholds", help="Thresholds YAML"),
    out: Path = typer.Option(Path("report"), "--out", help="Report directory"),
    normalizers: Path | None = typer.Option(
        None, "--normalizers", help="Normaliser config YAML"
    ),
    judge_name: str = typer.Option("null", "--judge", help="null, demo or llm"),
    reviewer_config: Path | None = typer.Option(
        None, "--reviewer-config", help="YAML describing individual reviewer formats and maps."
    ),
    seed: int = typer.Option(42, "--seed", help="Canary seed"),
    redact: bool = typer.Option(True, "--redact/--no-redact", help="Redact emails and phones"),
    baseline: Path | None = typer.Option(
        None, "--human2", help="Second human log for baseline"
    ),
    reviewers: list[Path] | None = typer.Option(
        None, "--reviewer", help="Additional human reviewer log. Repeat for more reviewers."
    ),
    cases: Path | None = typer.Option(
        None, "--cases", help="Case manifest (one case_id per line or JSONL)"
    ),
    agent_format: str = typer.Option("auto", "--agent-format"),
    human_format: str = typer.Option("auto", "--human-format"),
    baseline_format: str = typer.Option("auto", "--baseline-format"),
    case_id_field: str | None = typer.Option(
        None, "--case-id-field", help="Case id field for experimental Foreguard ledgers"
    ),
    case_map: Path | None = typer.Option(
        None, "--case-map", help="Foreguard field mapping YAML"
    ),
    csv_map: Path | None = typer.Option(
        None, "--human-csv-map", help="CSV column mapping YAML"
    ),
    agent_field_map: Path | None = typer.Option(
        None, "--agent-field-map", help="Agent JSONL field mapping YAML"
    ),
    human_field_map: Path | None = typer.Option(
        None, "--human-field-map", help="Human JSONL field mapping YAML"
    ),
) -> None:
    """Run the full pipeline and write reports."""

    try:
        result = run_files(
            agent_path=agent,
            human_path=human,
            policy_path=policy,
            thresholds_path=thresholds,
            normalizers_path=normalizers,
            judge=_judge(judge_name),
            seed=seed,
            baseline_path=baseline,
            reviewer_paths=reviewers,
            reviewer_inputs=load_reviewer_config(reviewer_config) if reviewer_config else None,
            agent_format=agent_format,
            human_format=human_format,
            baseline_format=baseline_format,
            case_id_field=case_id_field,
            case_map=case_map,
            csv_map=csv_map,
            cases_path=cases,
            agent_field_map=agent_field_map,
            human_field_map=human_field_map,
        )
        report_paths = write_reports(result, out, redact=redact)
    except ShadowEvalError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=3) from exc

    _print_verdict(result)
    typer.echo(f"Report: {report_paths['html']}")
    raise typer.Exit(code=result.evaluation.verdict.exit_code)


@app.command()
def demo(
    out: Path = typer.Option(Path("report/demo"), "--out", help="Report directory"),
    data: Path = typer.Option(
        Path("examples/helpdesk"), "--data", help="Directory for generated demo data"
    ),
    seed: int = typer.Option(42, "--seed", help="Generator and canary seed"),
) -> None:
    """Generate the synthetic demo, run it, and print the report path."""

    try:
        result, reports, paths = run_demo(data_dir=data, report_dir=out, seed=seed)
    except ShadowEvalError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    _print_verdict(result)
    typer.echo(f"Demo data: {paths.agent.parent}")
    typer.echo(f"Report: {reports['html']}")


@app.command()
def compare(
    base: Annotated[Path, typer.Argument(metavar="BASE.json")],
    head: Annotated[Path, typer.Argument(metavar="HEAD.json")],
) -> None:
    """Compare two saved reports offline (BASE -> HEAD)."""

    try:
        result = compare_reports(base, head)
    except ShadowEvalError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=3) from exc
    typer.echo(result)


@app.command()
def validate(
    file: Path = typer.Argument(..., exists=True, dir_okay=False),
    fmt: str = typer.Option("auto", "--format", help="jsonl, csv, foreguard or auto"),
    source: str = typer.Option("auto", "--source", help="agent, human or auto"),
    case_id_field: str | None = typer.Option(None, "--case-id-field"),
    case_map: Path | None = typer.Option(None, "--case-map", exists=True),
    csv_map: Path | None = typer.Option(None, "--csv-map", exists=True),
    json_output: bool = typer.Option(False, "--json", help="Print one JSON object"),
    field_map: Path | None = typer.Option(None, "--field-map", help="JSONL field mapping YAML"),
) -> None:
    """Parse and validate one input file without running the evaluation."""

    try:
        if source == "auto":
            try:
                loaded = load_input(
                    file,
                    source=Source.AGENT,
                    fmt=fmt,
                    case_id_field=case_id_field,
                    case_map=case_map,
                    csv_map=csv_map,
                    field_map=field_map,
                )
            except ShadowEvalError as exc:
                if "conflicts" not in str(exc):
                    raise
                loaded = load_input(
                    file,
                    source=Source.HUMAN,
                    fmt=fmt,
                    case_id_field=case_id_field,
                    case_map=case_map,
                    csv_map=csv_map,
                    field_map=field_map,
                )
        else:
            if source not in ("agent", "human"):
                raise typer.BadParameter("source must be agent, human or auto")
            loaded = load_input(
                file,
                source=Source(source),
                fmt=fmt,
                case_id_field=case_id_field,
                case_map=case_map,
                csv_map=csv_map,
                field_map=field_map,
            )
    except ShadowEvalError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    case_count = len({action.case_id for action in loaded.actions})
    if json_output:
        summary = {
            "file": str(file),
            "actions": len(loaded.actions),
            "cases": case_count,
            "synthetic": loaded.metadata.synthetic,
            "agent_model": loaded.metadata.agent_model,
            "notes": loaded.notes,
        }
        typer.echo(json.dumps(summary))
        return

    typer.echo(f"File: {file}")
    typer.echo(f"Actions: {len(loaded.actions)}")
    typer.echo(f"Cases: {case_count}")
    typer.echo(f"Synthetic: {loaded.metadata.synthetic}")
    typer.echo(f"Agent model: {loaded.metadata.agent_model or 'unknown'}")
    for note in loaded.notes:
        typer.echo(f"Note: {note}")


if __name__ == "__main__":
    app()
