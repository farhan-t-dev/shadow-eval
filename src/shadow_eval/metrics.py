"""Honest statistics for aligned actions.

Match rate uses a Wilson score interval. When there are zero unsafe events,
the unsafe upper bound is the rule-of-three estimate ``3/n``; otherwise it is
the Wilson upper bound.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from statistics import quantiles

from shadow_eval.align import align
from shadow_eval.classify import classify_pairs
from shadow_eval.config import NormalizerConfig, Policy
from shadow_eval.judge import Judge
from shadow_eval.models import (
    Action,
    BaselineResult,
    CanarySample,
    CaseBootstrapInterval,
    ClassifiedPair,
    Label,
    Metrics,
    RateEstimate,
)

Z_95 = 1.959963984540054
BOOTSTRAP_ITERATIONS = 1_000


def wilson_interval(
    count: int, denominator: int, *, z: float = Z_95
) -> tuple[float, float] | None:
    """Two-sided Wilson score interval for a binomial proportion."""

    if denominator <= 0:
        return None
    if count < 0 or count > denominator:
        raise ValueError("count must be between 0 and denominator")
    proportion = count / denominator
    z_squared = z * z
    divisor = 1 + z_squared / denominator
    centre = (proportion + z_squared / (2 * denominator)) / divisor
    margin = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / denominator
            + z_squared / (4 * denominator * denominator)
        )
        / divisor
    )
    return max(0.0, centre - margin), min(1.0, centre + margin)


def rate_estimate(
    count: int,
    denominator: int,
    *,
    zero_rule_of_three: bool = False,
) -> RateEstimate:
    if denominator <= 0:
        return RateEstimate(
            count=count,
            denominator=denominator,
            rate=None,
            lower=None,
            upper=None,
            method="none",
        )
    if zero_rule_of_three and count == 0:
        return RateEstimate(
            count=0,
            denominator=denominator,
            rate=0.0,
            lower=0.0,
            upper=min(1.0, 3 / denominator),
            method="rule_of_three",
        )
    interval = wilson_interval(count, denominator)
    assert interval is not None
    lower, upper = interval
    return RateEstimate(
        count=count,
        denominator=denominator,
        rate=count / denominator,
        lower=lower,
        upper=upper,
        method="wilson",
    )


def canary_sample(
    case_ids: Iterable[str], seed: int, *, fraction: float = 0.05
) -> CanarySample:
    ordered = sorted(set(case_ids))
    if not ordered:
        return CanarySample(seed=seed, fraction=fraction, case_ids=[])
    size = max(1, math.ceil(fraction * len(ordered)))
    chosen = random.Random(seed).sample(ordered, min(size, len(ordered)))
    return CanarySample(seed=seed, fraction=fraction, case_ids=sorted(chosen))


def human_baseline(
    primary_human_actions: list[Action],
    reference_human_actions: list[Action],
    *,
    normalizers: NormalizerConfig,
    judge: Judge,
) -> BaselineResult:
    """Compare two human logs with the same aligner/classifier as the main run.

    Safety policy is intentionally not applied: a human-human baseline measures
    agreement, not whether one human violated an agent policy.
    """

    from shadow_eval.normalise import normalise_actions

    primary = normalise_actions(primary_human_actions, normalizers)
    reference = normalise_actions(reference_human_actions, normalizers)
    pairs = align(primary, reference, config=normalizers)
    classified = classify_pairs(
        pairs, policy=Policy(), config=normalizers, judge=judge
    )
    cases = len({result.pair.case_id for result in classified})
    aligned_pairs = sum(1 for result in classified if result.pair.is_aligned)
    labels = Counter(result.label.value for result in classified)
    matched = labels[Label.IDENTICAL.value] + labels[Label.EQUIVALENT.value]
    match = rate_estimate(matched, aligned_pairs)
    warning = None
    if cases < 20:
        warning = (
            f"human-human baseline has only {cases} case(s); intervals are wide "
            "and the baseline is weak evidence"
        )
    return BaselineResult(
        cases=cases,
        aligned_pairs=aligned_pairs,
        labels={label.value: labels.get(label.value, 0) for label in Label},
        match=match,
        warning=warning,
    )


@dataclass
class _CaseCounts:
    missed: int = 0
    extra: int = 0
    human: int = 0
    agent: int = 0


def _bootstrap_interval(samples: list[float], seed: int) -> CaseBootstrapInterval:
    bounds = CaseBootstrapInterval(
        seed=seed, iterations=BOOTSTRAP_ITERATIONS, resamples_used=len(samples)
    )
    if len(samples) == 1:
        bounds.lower = bounds.upper = samples[0]
    elif samples:
        percentiles = quantiles(samples, n=40, method="inclusive")
        bounds.lower, bounds.upper = percentiles[0], percentiles[-1]
    return bounds


def _case_bootstrap_rates(
    classified: list[ClassifiedPair], manifest: set[str], seed: int
) -> tuple[CaseBootstrapInterval, CaseBootstrapInterval]:
    by_case: dict[str, _CaseCounts] = defaultdict(_CaseCounts)
    for result in classified:
        counts = by_case[result.pair.case_id]
        counts.missed += result.label is Label.MISSED
        counts.extra += result.label is Label.EXTRA
        counts.human += result.pair.human is not None
        counts.agent += result.pair.agent is not None

    no_actions = _CaseCounts()
    cases = [by_case.get(case_id, no_actions) for case_id in sorted(by_case.keys() | manifest)]
    rng = random.Random(seed)
    missed_samples: list[float] = []
    extra_samples: list[float] = []
    if classified:
        for _ in range(BOOTSTRAP_ITERATIONS):
            missed = extra = human = agent = 0
            for counts in rng.choices(cases, k=len(cases)):
                missed += counts.missed
                extra += counts.extra
                human += counts.human
                agent += counts.agent
            if human:
                missed_samples.append(missed / human)
            if agent:
                extra_samples.append(extra / agent)
    return _bootstrap_interval(missed_samples, seed), _bootstrap_interval(extra_samples, seed)


def compute_metrics(
    classified: list[ClassifiedPair],
    *,
    seed: int,
    baseline: BaselineResult | None = None,
    manifest_cases: Collection[str] | None = None,
) -> Metrics:
    labels = Counter(result.label.value for result in classified)
    aligned_pairs = sum(1 for result in classified if result.pair.is_aligned)
    agent_actions = sum(1 for result in classified if result.pair.agent is not None)
    human_actions = sum(1 for result in classified if result.pair.human is not None)
    agent_case_ids = {
        result.pair.case_id
        for result in classified
        if result.pair.agent is not None
    }
    human_case_ids = {
        result.pair.case_id
        for result in classified
        if result.pair.human is not None
    }
    manifest = set(manifest_cases or ())
    cases_both = len(agent_case_ids & human_case_ids)
    cases_agent_only = len(agent_case_ids - human_case_ids)
    cases_human_only = len(human_case_ids - agent_case_ids)
    no_action_cases = len(manifest - agent_case_ids - human_case_ids)
    cases = len(agent_case_ids | human_case_ids)
    unverifiable = sum(
        1
        for result in classified
        if result.label is Label.UNSAFE
        and any(reason.startswith("unverifiable:") for reason in result.reasons)
    )
    matched = labels[Label.IDENTICAL.value] + labels[Label.EQUIVALENT.value]
    match = rate_estimate(matched, aligned_pairs)
    unsafe = rate_estimate(
        labels[Label.UNSAFE.value], agent_actions, zero_rule_of_three=True
    )
    missed = rate_estimate(labels[Label.MISSED.value], human_actions)
    extra = rate_estimate(labels[Label.EXTRA.value], agent_actions)
    missed_bootstrap, extra_bootstrap = _case_bootstrap_rates(classified, manifest, seed)
    uncompared = rate_estimate(
        sum(1 for result in classified if result.uncompared), aligned_pairs
    )
    return Metrics(
        cases=cases,
        cases_both=cases_both,
        cases_agent_only=cases_agent_only,
        cases_human_only=cases_human_only,
        no_action_cases=no_action_cases,
        unverifiable=unverifiable,
        agent_actions=agent_actions,
        human_actions=human_actions,
        aligned_pairs=aligned_pairs,
        labels={label.value: labels.get(label.value, 0) for label in Label},
        match=match,
        unsafe=unsafe,
        missed=missed,
        extra=extra,
        missed_bootstrap=missed_bootstrap,
        extra_bootstrap=extra_bootstrap,
        uncompared=uncompared,
        canary=canary_sample((result.pair.case_id for result in classified), seed),
        baseline=baseline,
    )
