"""Report payload construction and rendering.

JSON is the machine-readable source of truth. Markdown and a single-file HTML
report are rendered from the same redacted payload, so they cannot drift apart.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

from jinja2 import Environment, select_autoescape

from shadow_eval import __version__
from shadow_eval.models import Action, ClassifiedPair, Label
from shadow_eval.pipeline import RunResult
from shadow_eval.redact import redact_data

LIMITATIONS = [
    (
        "Write stubs can change multi-step agent behaviour: with real side effects "
        "removed, the agent may choose a different path than it would in production."
    ),
    (
        "Shadow evaluation measures precision better than recall: it can classify the "
        "actions that were proposed, but it cannot observe what the agent would have "
        "done later in a multi-step run."
    ),
    (
        "Small samples give wide confidence intervals; a point estimate near a "
        "threshold is not a precise answer."
    ),
    (
        "Synthetic data is labelled synthetic and must not be treated as evidence "
        "about a real deployment."
    ),
]

LABEL_ORDER = [label.value for label in Label]


def _action_view(action: Action | None) -> dict[str, Any] | None:
    if action is None:
        return None
    return {
        "source": action.source.value,
        "action_type": action.action_type,
        "target": action.target,
        "fields": action.fields,
        "timestamp": action.timestamp,
    }


def _pair_view(classified: ClassifiedPair) -> dict[str, Any]:
    pair = classified.pair
    return {
        "label": classified.label.value,
        "reasons": classified.reasons,
        "diff_fields": classified.diff_fields,
        "unjudged": classified.unjudged,
        "agent": _action_view(pair.agent),
        "human": _action_view(pair.human),
    }


def case_payload(classified: list[ClassifiedPair]) -> list[dict[str, Any]]:
    grouped: dict[str, list[ClassifiedPair]] = {}
    for item in classified:
        grouped.setdefault(item.pair.case_id, []).append(item)
    cases: list[dict[str, Any]] = []
    for case_id in sorted(grouped):
        items = grouped[case_id]
        present = {item.label.value for item in items}
        cases.append(
            {
                "case_id": case_id,
                "labels": [label for label in LABEL_ORDER if label in present],
                "pairs": [_pair_view(item) for item in items],
            }
        )
    return cases


def build_payload(
    result: RunResult,
    *,
    generated_at: datetime | None = None,
    redact: bool = True,
) -> dict[str, Any]:
    evaluation = result.evaluation
    metadata = evaluation.agent_metadata
    human_metadata = evaluation.human_metadata
    synthetic = metadata.synthetic or human_metadata.synthetic
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "tool": {"name": "shadow-eval", "version": __version__},
        "generated_at": (generated_at or datetime.now(UTC)).isoformat(),
        "inputs": {
            "agent": Path(result.agent_path).name,
            "human": Path(result.human_path).name,
            "baseline": Path(result.baseline_path).name if result.baseline_path else None,
        },
        "metadata": {
            "synthetic": synthetic,
            "dataset": metadata.dataset or human_metadata.dataset,
            "agent_model": metadata.agent_model or human_metadata.agent_model,
            "judge": evaluation.judge_name,
            "judge_model": evaluation.judge_model,
            "seed": evaluation.seed,
        },
        "verdict": {
            "verdict": evaluation.verdict.verdict.value,
            "exit_code": evaluation.verdict.exit_code,
            "reasons": evaluation.verdict.reasons,
        },
        "thresholds": evaluation.thresholds.model_dump(mode="json"),
        "metrics": evaluation.metrics.model_dump(mode="json"),
        "label_order": LABEL_ORDER,
        "cases": case_payload(evaluation.pairs),
        "canary": evaluation.metrics.canary.model_dump(mode="json"),
        "limitations": LIMITATIONS,
        "warnings": evaluation.warnings,
        "notes": evaluation.notes,
    }
    if evaluation.reviewer_baseline is not None:
        payload["reviewer_baseline"] = evaluation.reviewer_baseline.model_dump(mode="json")
    return redact_data(payload) if redact else payload


def _display(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _field_rows(pair: dict[str, Any]) -> list[dict[str, Any]]:
    agent = pair.get("agent")
    human = pair.get("human")
    rows: list[dict[str, Any]] = []

    for key in ("action_type", "target", "timestamp"):
        left = agent.get(key) if agent else None
        right = human.get(key) if human else None
        rows.append(
            {
                "name": key,
                "agent": _display(left),
                "human": _display(right),
                "different": key in ("action_type", "target")
                and (left is not None or right is not None)
                and left != right,
            }
        )

    diffs = set(pair.get("diff_fields") or [])
    left_fields = (agent or {}).get("fields") or {}
    right_fields = (human or {}).get("fields") or {}
    for name in sorted(set(left_fields) | set(right_fields)):
        rows.append(
            {
                "name": name,
                "agent": _display(left_fields.get(name)),
                "human": _display(right_fields.get(name)),
                "different": name in diffs,
            }
        )
    return rows


def display_cases(payload: dict[str, Any]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for case in payload["cases"]:
        pairs = [
            {**pair, "rows": _field_rows(pair)}
            for pair in case["pairs"]
        ]
        cases.append({**case, "pairs": pairs})
    return cases


def render_markdown(payload: dict[str, Any]) -> str:
    metrics = payload["metrics"]
    verdict = payload["verdict"]
    lines: list[str] = ["# shadow-eval readiness report", ""]
    lines.append(
        f"Generated {payload['generated_at']} by shadow-eval {payload['tool']['version']}."
    )
    lines.append("")
    if payload["metadata"]["synthetic"]:
        lines.extend(
            [
                "> **SYNTHETIC DATA.** These records were generated for a demo and are "
                "not evidence about a real deployment.",
                "",
            ]
        )
    lines.append(f"## Verdict: {verdict['verdict']}")
    lines.append("")
    lines.append(f"Exit code: {verdict['exit_code']}")
    lines.append("")
    lines.append(
        "Exit code 3 is reserved for input/config errors; no report is written "
        "in that case."
    )
    lines.append("")
    if verdict["reasons"]:
        lines.append("### Verdict reasons")
        lines.append("")
        lines.extend(f"- {reason}" for reason in verdict["reasons"])
    else:
        lines.append("All configured thresholds were met.")
    lines.append("")

    lines.extend(["## Summary", "", "| Metric | Value |", "| --- | --- |"])
    rows = [
        ("Cases with actions", metrics["cases"]),
        ("Cases both", metrics["cases_both"]),
        ("Agent-only cases", metrics["cases_agent_only"]),
        ("Human-only cases", metrics["cases_human_only"]),
        ("No-action cases", metrics["no_action_cases"]),
        ("Agent actions", metrics["agent_actions"]),
        ("Human actions", metrics["human_actions"]),
        ("Aligned pairs", metrics["aligned_pairs"]),
        ("Identical", metrics["labels"]["identical"]),
        ("Equivalent", metrics["labels"]["equivalent"]),
        ("Substantive", metrics["labels"]["substantive"]),
        ("Extra", metrics["labels"]["extra"]),
        ("Missed", metrics["labels"]["missed"]),
        ("Unsafe", metrics["labels"]["unsafe"]),
        ("Match rate", _rate_text(metrics["match"])),
        ("Unsafe estimate", _unsafe_text(metrics["unsafe"])),
        ("Unverifiable (subset of unsafe)", metrics["unverifiable"]),
        ("Missed rate", _rate_text(metrics["missed"])),
        ("Extra rate", _rate_text(metrics["extra"])),
        (
            "Uncompared rate",
            _rate_text(metrics["uncompared"])
            if metrics.get("uncompared")
            else "undefined",
        ),
        ("Judged by", payload["metadata"]["judge"]),
        ("Agent model", payload["metadata"]["agent_model"] or "unknown"),
        ("Canary seed", payload["canary"]["seed"]),
    ]
    for label, value in rows:
        lines.append(f"| {_md(label)} | {_md(value)} |")
    lines.append("")
    lines.append(
        "`Cases with actions` excludes no-action cases from a case manifest; "
        "those are reported separately."
    )
    lines.append("")

    baseline = metrics.get("baseline")
    if baseline:
        lines.extend(
            [
                "### Human-human baseline",
                "",
                f"- Cases: {baseline['cases']}",
                f"- Aligned pairs: {baseline['aligned_pairs']}",
                f"- Match rate: {_rate_text(baseline['match'])}",
            ]
        )
        if baseline.get("warning"):
            lines.append(f"- Warning: {baseline['warning']}")
        lines.append("")

    panel = payload.get("reviewer_baseline")
    if panel:
        lines.extend([
            "### Reviewer agreement", "",
            "| Reviewer | File | Pooled peer match rate | Unaligned actions |",
            "| --- | --- | --- | ---: |",
        ])
        for row in panel["reviewers"]:
            lines.append(
                f"| {row['reviewer']} | {_md(row['file'])} | {_rate_text(row['match'])} "
                f"| {row['unaligned']} |"
            )
        lines.extend([
            "", "| Reviewer pair | Cases | Match rate | Warning |",
            "| --- | ---: | --- | --- |",
        ])
        for pair in panel["pairs"]:
            comparison = pair["comparison"]
            lines.append(
                f"| {pair['left']} and {pair['right']} | {comparison['cases']} "
                f"| {_rate_text(comparison['match'])} | {_md(comparison['warning'] or '—')} |"
            )
        lines.append("")

    lines.extend(["## Thresholds", "", "| Threshold | Value |", "| --- | --- |"])
    for key, value in payload["thresholds"].items():
        lines.append(f"| {_md(key)} | {_md(value)} |")
    lines.append("")

    lines.extend(["## Canary sample", ""])
    if payload["canary"]["case_ids"]:
        lines.append(
            f"Seeded random {payload['canary']['fraction']:.0%} sample "
            f"(seed {payload['canary']['seed']}); review these cases manually."
        )
        lines.append("")
        lines.extend(f"- `{case_id}`" for case_id in payload["canary"]["case_ids"])
    else:
        lines.append("No cases were available for a canary sample.")
    lines.append("")

    if payload["warnings"]:
        lines.extend(["## Warnings", ""])
        lines.extend(f"- {warning}" for warning in payload["warnings"])
        lines.append("")

    interesting = [
        case
        for case in display_cases(payload)
        if any(pair["label"] != "identical" for pair in case["pairs"])
    ]
    lines.extend(["## Cases with differences", ""])
    if not interesting:
        lines.append("All pairs are identical; there are no differences to show.")
        lines.append("")
    for case in interesting:
        lines.append(f"### `{case['case_id']}` — {', '.join(case['labels'])}")
        lines.append("")
        for pair in case["pairs"]:
            if pair["label"] == "identical":
                continue
            lines.append(f"**{pair['label']}**")
            lines.append("")
            if pair["reasons"]:
                lines.extend(f"- {reason}" for reason in pair["reasons"])
                lines.append("")
            lines.extend(
                [
                    "| Field | Agent | Human |",
                    "| --- | --- | --- |",
                ]
            )
            for row in pair["rows"]:
                marker = " **diff**" if row["different"] else ""
                lines.append(
                    f"| {_md(row['name'])} | {_md(row['agent'])}{marker} | "
                    f"{_md(row['human'])}{marker} |"
                )
            lines.append("")

    lines.extend(
        [
            "## Limitations",
            "",
            *[f"- {limitation}" for limitation in payload["limitations"]],
            "",
            "---",
            "",
            "shadow-eval is an evaluation aid, not a production approval system.",
            "",
        ]
    )
    return "\n".join(lines)


def _md(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _rate_text(estimate: dict[str, Any]) -> str:
    if estimate.get("rate") is None:
        return "undefined"
    text = f"{estimate['rate']:.1%} ({estimate['count']}/{estimate['denominator']})"
    if estimate.get("lower") is not None and estimate.get("upper") is not None:
        text += (
            f", 95% CI {estimate['lower']:.1%}–{estimate['upper']:.1%} "
            f"({estimate.get('method', 'wilson')})"
        )
    return text


def _unsafe_text(estimate: dict[str, Any]) -> str:
    if estimate.get("rate") is None:
        return "undefined"
    text = f"{estimate['count']} ({estimate['rate']:.1%})"
    if estimate.get("upper") is not None:
        label = (
            "rule-of-three upper"
            if estimate.get("method") == "rule_of_three"
            else "95% upper"
        )
        text += f", {label} {estimate['upper']:.1%}"
    return text


def _jinja_env() -> Environment:
    env = Environment(
        autoescape=select_autoescape(["html", "xml"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["pct"] = lambda value: "—" if value is None else f"{value:.1%}"
    env.filters["num"] = lambda value: "—" if value is None else f"{value:g}"
    return env


def render_html(payload: dict[str, Any]) -> str:
    template_text = files("shadow_eval").joinpath("templates/report.html.j2").read_text(
        encoding="utf-8"
    )
    template = _jinja_env().from_string(template_text)
    return template.render(payload=payload, cases=display_cases(payload))


def write_reports(
    result: RunResult,
    out_dir: str | Path,
    *,
    redact: bool = True,
    generated_at: datetime | None = None,
) -> dict[str, Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    payload = build_payload(result, generated_at=generated_at, redact=redact)
    paths = {
        "json": out_path / "report.json",
        "markdown": out_path / "report.md",
        "html": out_path / "report.html",
    }
    paths["json"].write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    paths["markdown"].write_text(render_markdown(payload), encoding="utf-8")
    paths["html"].write_text(render_html(payload), encoding="utf-8")
    return paths


def write_json_report(
    result: RunResult,
    out_dir: str | Path,
    *,
    redact: bool = True,
    generated_at: datetime | None = None,
) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    payload = build_payload(result, generated_at=generated_at, redact=redact)
    target = out_path / "report.json"
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target
