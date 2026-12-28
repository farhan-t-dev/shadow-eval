"""Offline comparison of two existing reports, without rerunning evaluation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from shadow_eval.exceptions import ReportError
from shadow_eval.models import CaseBootstrapInterval, Label, RateEstimate
from shadow_eval.report_schema import REPORT_SCHEMA_VERSION, ReportPayload


def _reject_constant(value: str) -> float:
    raise ValueError(f"{value} is not a finite JSON number")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite JSON number")
    return number


def _read_report(path: Path) -> dict[str, Any]:
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ReportError(f"cannot read {path}: {exc}") from exc
    try:
        payload = json.loads(content, parse_constant=_reject_constant, parse_float=_finite_float)
    except (ValueError, RecursionError) as exc:
        raise ReportError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(payload, dict):
        raise ReportError(f"{path}: expected a report JSON object")
    if not isinstance(payload.get("schema_version"), str):
        raise ReportError(f"{path}: missing or invalid schema_version")
    return payload


def _validate_report(path: Path, payload: dict[str, Any]) -> ReportPayload:
    if payload["schema_version"] != REPORT_SCHEMA_VERSION:
        raise ReportError(
            f"{path}: unsupported schema_version {payload['schema_version']!r}; "
            f"expected {REPORT_SCHEMA_VERSION!r}"
        )
    try:
        # JSON-mode strict validation accepts serialized enums but rejects type coercion.
        report = ReportPayload.model_validate_json(json.dumps(payload), strict=True)
    except ValidationError as exc:
        # Do not print report values (which may contain unredacted user data).
        details = "; ".join(
            f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
            for error in exc.errors(include_input=False, include_url=False)
        )
        raise ReportError(f"{path}: invalid report ({details})") from exc
    if len({case.case_id for case in report.cases}) != len(report.cases):
        raise ReportError(f"{path}: duplicate case_id in report")
    return report


def _percent(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.2%}"


def _interval(lower: float | None, upper: float | None, method: str) -> str:
    return f"{method} {_percent(lower)}..{_percent(upper)}"


def _rate(estimate: RateEstimate) -> str:
    if estimate.method == "none":
        return f"{_percent(estimate.rate)} ({estimate.count}/{estimate.denominator})"
    return (
        f"{_percent(estimate.rate)} ({estimate.count}/{estimate.denominator}; "
        f"{_interval(estimate.lower, estimate.upper, estimate.method)})"
    )


def _rate_delta(base: RateEstimate, head: RateEstimate) -> str:
    if base.rate is None or head.rate is None:
        return "unavailable"
    return f"{100 * (head.rate - base.rate):+.2f} pp"


def _bootstrap(interval: CaseBootstrapInterval | None) -> str:
    if interval is None:
        return "unavailable"
    return _interval(interval.lower, interval.upper, interval.method)


def _judge_statistics(base: ReportPayload, head: ReportPayload) -> list[str]:
    before, after = base.metadata.judge_statistics, head.metadata.judge_statistics
    if before is None and after is None:
        return ["Judge statistics: unavailable in both reports"]
    lines = ["Judge statistics:"]
    for name in ("requests", "retries", "cache_hits", "cache_misses"):
        old = getattr(before, name) if before is not None else None
        new = getattr(after, name) if after is not None else None
        delta = f"{new - old:+d}" if old is not None and new is not None else "unavailable"
        lines.append(
            f"  {name}: {old if old is not None else 'unavailable'} -> "
            f"{new if new is not None else 'unavailable'} (delta: {delta})"
        )
    return lines


def _labels(labels: set[Label]) -> str:
    return ", ".join(label.value for label in Label if label in labels) or "none"


def _cases(base: ReportPayload, head: ReportPayload) -> list[str]:
    before = {case.case_id: set(case.labels) for case in base.cases}
    after = {case.case_id: set(case.labels) for case in head.cases}
    changed = [
        f"  {json.dumps(case_id)}: {_labels(before[case_id])} -> {_labels(after[case_id])}"
        for case_id in sorted(before.keys() & after.keys())
        if before[case_id] != after[case_id]
    ]
    added = [f"  {json.dumps(case_id)}" for case_id in sorted(after.keys() - before.keys())]
    removed = [f"  {json.dumps(case_id)}" for case_id in sorted(before.keys() - after.keys())]
    return [
        "Changed cases:", *(changed or ["  none"]),
        "Added cases (HEAD only):", *(added or ["  none"]),
        "Removed cases (BASE only):", *(removed or ["  none"]),
    ]


def render_comparison(base: ReportPayload, head: ReportPayload) -> str:
    """Describe recorded report differences without recomputing or gating a verdict."""
    lines = [
        f"Report schema_version: {base.schema_version}",
        f"Verdict: {base.verdict.verdict.value} -> {head.verdict.verdict.value}",
    ]
    for name in ("match", "unsafe", "missed", "extra"):
        before = getattr(base.metrics, name)
        after = getattr(head.metrics, name)
        lines.append(
            f"{name.title()} rate: {_rate(before)} -> {_rate(after)} "
            f"(delta: {_rate_delta(before, after)})"
        )
        if name in ("missed", "extra"):
            base_interval = getattr(base.metrics, f"{name}_bootstrap")
            head_interval = getattr(head.metrics, f"{name}_bootstrap")
            if base_interval is not None or head_interval is not None:
                lines.append(
                    f"  Case bootstrap: {_bootstrap(base_interval)} -> {_bootstrap(head_interval)}"
                )
    lines.extend(_judge_statistics(base, head))
    lines.extend(_cases(base, head))
    return "\n".join(lines)


def compare_reports(base_path: Path, head_path: Path) -> str:
    """Load and validate both reports before rendering a comparison."""
    base = _read_report(base_path)
    head = _read_report(head_path)
    if base["schema_version"] != head["schema_version"]:
        raise ReportError(
            f"schema_version mismatch: {base_path}={base['schema_version']!r}, "
            f"{head_path}={head['schema_version']!r}"
        )
    return render_comparison(
        _validate_report(base_path, base),
        _validate_report(head_path, head),
    )
