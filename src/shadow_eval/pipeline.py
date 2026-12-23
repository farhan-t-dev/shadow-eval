"""End-to-end evaluation pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from shadow_eval.adapters import load_case_manifest, load_input
from shadow_eval.align import align
from shadow_eval.classify import classify_pairs
from shadow_eval.config import (
    NormalizerConfig,
    Policy,
    ReviewerInput,
    load_normalizers,
    load_policy,
    load_thresholds,
)
from shadow_eval.exceptions import AdapterError
from shadow_eval.judge import Judge, LLMJudge, NullJudge, judge_warnings
from shadow_eval.metrics import compute_metrics, human_baseline, reviewer_baseline
from shadow_eval.models import (
    Action,
    Evaluation,
    InputMetadata,
    Source,
    Thresholds,
)
from shadow_eval.normalise import normalise_actions, normalise_case_id
from shadow_eval.verdict import evaluate_verdict


@dataclass(frozen=True)
class RunResult:
    evaluation: Evaluation
    agent_path: str
    human_path: str
    baseline_path: str | None = None
    notes: list[str] = field(default_factory=list)


def _strip_leading_zeros(case_id: str) -> str:
    if case_id.isdigit():
        return case_id.lstrip("0") or "0"
    return case_id


def _leading_zero_case_warning(
    agent_actions: list[Action], human_actions: list[Action]
) -> str | None:
    agent_ids = {action.case_id for action in agent_actions}
    human_ids = {action.case_id for action in human_actions}
    humans_by_stripped: dict[str, set[str]] = {}
    for human_id in human_ids:
        humans_by_stripped.setdefault(_strip_leading_zeros(human_id), set()).add(
            human_id
        )

    matches: list[str] = []
    for agent_id in sorted(agent_ids):
        if agent_id in human_ids:
            continue
        candidates = humans_by_stripped.get(_strip_leading_zeros(agent_id), set())
        if any(candidate != agent_id for candidate in candidates):
            matches.append(agent_id)

    if not matches:
        return None
    preview = ", ".join(matches[:5])
    if len(matches) > 5:
        preview += f" and {len(matches) - 5} more"
    return (
        f"{len(matches)} case id(s) match across the logs only after stripping "
        f"leading zeros: {preview}; set case_id_strip_leading_zeros: true to "
        "unify them"
    )


def evaluate(
    agent_actions: list[Action],
    human_actions: list[Action],
    *,
    policy: Policy,
    thresholds: Thresholds,
    normalizers: NormalizerConfig,
    judge: Judge | None = None,
    seed: int = 42,
    baseline_actions: list[Action] | None = None,
    agent_metadata: InputMetadata | None = None,
    human_metadata: InputMetadata | None = None,
    notes: list[str] | None = None,
    manifest_cases: list[str] | None = None,
    reviewer_logs: list[tuple[str, list[Action]]] | None = None,
) -> Evaluation:
    """Evaluate in-memory actions using the supplied judge."""

    judge = judge or NullJudge()
    if isinstance(judge, LLMJudge):
        judge.start_run()
    agent_metadata = agent_metadata or InputMetadata()
    human_metadata = human_metadata or InputMetadata()

    normalised_agents = normalise_actions(agent_actions, normalizers)
    normalised_humans = normalise_actions(human_actions, normalizers)
    normalised_manifest = (
        None
        if manifest_cases is None
        else [normalise_case_id(case_id, normalizers) for case_id in manifest_cases]
    )
    pairs = align(normalised_agents, normalised_humans, config=normalizers)
    classified = classify_pairs(
        pairs, policy=policy, config=normalizers, judge=judge
    )

    baseline = None
    if baseline_actions is not None:
        baseline = human_baseline(
            human_actions,
            baseline_actions,
            normalizers=normalizers,
            judge=judge,
        )
    panel = (
        reviewer_baseline(reviewer_logs, normalizers=normalizers, judge=judge)
        if reviewer_logs
        else None
    )

    metrics = compute_metrics(
        classified,
        seed=seed,
        baseline=baseline,
        manifest_cases=normalised_manifest,
    )
    verdict = evaluate_verdict(metrics, thresholds)

    agent_model = agent_metadata.agent_model or human_metadata.agent_model
    warnings = judge_warnings(judge, agent_model)
    if not normalizers.case_id_strip_leading_zeros:
        leading_zero_warning = _leading_zero_case_warning(
            normalised_agents, normalised_humans
        )
        if leading_zero_warning:
            warnings.append(leading_zero_warning)
    if baseline is not None and baseline.warning:
        warnings.append(baseline.warning)
    one_sided_count = sum(len(result.one_sided_fields) for result in classified)
    if one_sided_count:
        warnings.append(
            f"one-sided fields: {one_sided_count} field occurrence(s) were present "
            "on only one side and ignored"
        )
    if metrics.cases:
        agent_share = metrics.cases_agent_only / metrics.cases
        human_share = metrics.cases_human_only / metrics.cases
        if agent_share > 0.20 or human_share > 0.20:
            warnings.append(
                f"one-sided case coverage: {metrics.cases_agent_only} agent-only "
                f"and {metrics.cases_human_only} human-only case(s) out of "
                f"{metrics.cases}"
            )
    if normalised_manifest is not None:
        log_case_ids = {action.case_id for action in normalised_agents} | {
            action.case_id for action in normalised_humans
        }
        missing = sorted(log_case_ids - set(normalised_manifest))
        if missing:
            preview = ", ".join(missing[:5])
            if len(missing) > 5:
                preview += f" and {len(missing) - 5} more"
            warnings.append(
                f"{len(missing)} case id(s) in the logs are not in the manifest: "
                f"{preview}"
            )

    all_notes = list(notes or [])
    return Evaluation(
        cases=metrics.cases,
        pairs=classified,
        metrics=metrics,
        verdict=verdict,
        thresholds=thresholds,
        agent_metadata=agent_metadata,
        human_metadata=human_metadata,
        judge_name=judge.name,
        judge_model=judge.model_name,
        reviewer_baseline=panel,
        judge_statistics=judge.statistics if isinstance(judge, LLMJudge) else None,
        seed=seed,
        warnings=warnings,
        notes=all_notes,
    )


def run_files(
    *,
    agent_path: str | Path,
    human_path: str | Path,
    policy_path: str | Path,
    thresholds_path: str | Path,
    normalizers_path: str | Path | None = None,
    out_dir: str | Path = "report",
    judge: Judge | None = None,
    seed: int = 42,
    baseline_path: str | Path | None = None,
    agent_format: str = "auto",
    human_format: str = "auto",
    baseline_format: str = "auto",
    reviewer_inputs: Sequence[ReviewerInput] | None = None,
    case_id_field: str | None = None,
    case_map: str | Path | None = None,
    csv_map: str | Path | None = None,
    cases_path: str | Path | None = None,
    agent_field_map: str | Path | None = None,
    human_field_map: str | Path | None = None,
    reviewer_paths: Sequence[str | Path] | None = None,
) -> RunResult:
    """Load files, evaluate, and return the result (report writing is separate)."""

    agent = load_input(
        agent_path, source=Source.AGENT, fmt=agent_format, field_map=agent_field_map
    )
    human = load_input(
        human_path,
        source=Source.HUMAN,
        fmt=human_format,
        case_id_field=case_id_field,
        case_map=case_map,
        csv_map=csv_map,
        field_map=human_field_map,
    )
    baseline = None
    if baseline_path is not None:
        baseline = load_input(
            baseline_path,
            source=Source.HUMAN,
            fmt=baseline_format,
            case_id_field=case_id_field,
            case_map=case_map,
            csv_map=csv_map,
        )

    notes = [*agent.notes, *human.notes]
    if baseline is not None:
        notes.extend(baseline.notes)
    reviewer_logs = None
    if reviewer_paths or reviewer_inputs:
        reviewer_logs = [(Path(human_path).name, human.actions)]
        known_paths = {Path(human_path).resolve()}
        if baseline_path is not None and baseline is not None:
            candidate = Path(baseline_path).resolve()
            if candidate in known_paths:
                raise AdapterError(f"duplicate reviewer input {baseline_path}")
            known_paths.add(candidate)
            reviewer_logs.append((Path(baseline_path).name, baseline.actions))
        for reviewer_path in reviewer_paths or ():
            candidate = Path(reviewer_path).resolve()
            if candidate in known_paths:
                raise AdapterError(f"duplicate reviewer input {reviewer_path}")
            known_paths.add(candidate)
            reviewer = load_input(
                reviewer_path,
                source=Source.HUMAN,
                fmt=baseline_format,
                case_id_field=case_id_field,
                case_map=case_map,
                csv_map=csv_map,
            )
            reviewer_logs.append((Path(reviewer_path).name, reviewer.actions))
            notes.extend(reviewer.notes)
        for item in reviewer_inputs or ():
            candidate = Path(item.path).resolve()
            if candidate in known_paths:
                raise AdapterError(f"duplicate reviewer input {item.path}")
            known_paths.add(candidate)
            try:
                reviewer = load_input(
                    item.path,
                    source=Source.HUMAN,
                    fmt=item.format,
                    case_id_field=item.case_id_field,
                    case_map=item.case_map,
                    csv_map=item.csv_map,
                    field_map=item.field_map,
                )
            except AdapterError as exc:
                detail = str(exc)
                reviewer_path = str(Path(item.path))
                if detail.startswith((f"{reviewer_path}:", f"cannot read {reviewer_path}:")):
                    raise
                raise AdapterError(f"reviewer {item.path}: {detail}") from exc
            reviewer_logs.append((Path(item.path).name, reviewer.actions))
            notes.extend(reviewer.notes)
    manifest_cases = load_case_manifest(cases_path) if cases_path is not None else None

    evaluation = evaluate(
        agent.actions,
        human.actions,
        policy=load_policy(policy_path),
        thresholds=load_thresholds(thresholds_path),
        normalizers=load_normalizers(normalizers_path),
        judge=judge,
        seed=seed,
        baseline_actions=baseline.actions if baseline is not None else None,
        agent_metadata=agent.metadata,
        human_metadata=human.metadata,
        notes=notes,
        manifest_cases=manifest_cases,
        reviewer_logs=reviewer_logs,
    )
    return RunResult(
        evaluation=evaluation,
        agent_path=str(agent_path),
        human_path=str(human_path),
        baseline_path=str(baseline_path) if baseline_path is not None else None,
        notes=notes,
    )
