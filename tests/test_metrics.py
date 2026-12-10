from __future__ import annotations

import pytest
from conftest import make_action

from shadow_eval.align import align
from shadow_eval.classify import classify_pairs
from shadow_eval.config import NormalizerConfig, Policy
from shadow_eval.judge import NullJudge
from shadow_eval.metrics import (
    canary_sample,
    compute_metrics,
    human_baseline,
    rate_estimate,
    wilson_interval,
)
from shadow_eval.models import ClassifiedPair, Label, Pair, Source


def test_wilson_interval_known_values() -> None:
    interval = wilson_interval(8, 10)
    assert interval is not None
    lower, upper = interval
    assert lower == pytest.approx(0.4902, abs=1e-4)
    assert upper == pytest.approx(0.9433, abs=1e-4)


def test_wilson_interval_zero_successes() -> None:
    interval = wilson_interval(0, 10)
    assert interval is not None
    lower, upper = interval
    assert lower == 0.0
    assert upper == pytest.approx(0.2775, abs=1e-4)


def test_wilson_invalid_inputs() -> None:
    assert wilson_interval(0, 0) is None
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_rule_of_three_for_zero_unsafe() -> None:
    estimate = rate_estimate(0, 100, zero_rule_of_three=True)
    assert estimate.method == "rule_of_three"
    assert estimate.rate == 0.0
    assert estimate.lower == 0.0
    assert estimate.upper == pytest.approx(0.03)


def test_wilson_used_for_nonzero_unsafe() -> None:
    estimate = rate_estimate(2, 100, zero_rule_of_three=True)
    assert estimate.method == "wilson"
    assert estimate.rate == pytest.approx(0.02)
    assert estimate.upper is not None and estimate.upper < 0.1


def test_empty_denominator_is_undefined() -> None:
    estimate = rate_estimate(0, 0)
    assert estimate.rate is None
    assert estimate.method == "none"


def test_canary_is_seeded_and_minimum_one() -> None:
    ids = [f"case-{index:03d}" for index in range(100)]
    first = canary_sample(ids, 7)
    second = canary_sample(reversed(ids), 7)
    assert first == second
    assert len(first.case_ids) == 5
    assert first.case_ids == sorted(first.case_ids)
    assert len(canary_sample(["a", "b", "c"], 1).case_ids) == 1
    assert canary_sample([], 1).case_ids == []


def classified(label: Label, case_id: str = "c1") -> ClassifiedPair:
    human = None if label is Label.EXTRA else make_action(case_id=case_id, source=Source.HUMAN)
    agent = None if label is Label.MISSED else make_action(case_id=case_id)
    return ClassifiedPair(
        pair=Pair(case_id=case_id, agent=agent, human=human),
        label=label,
    )


def test_compute_metrics_counts_and_rates() -> None:
    results = [
        classified(Label.IDENTICAL),
        classified(Label.IDENTICAL),
        classified(Label.IDENTICAL),
        classified(Label.EQUIVALENT),
        classified(Label.SUBSTANTIVE),
        classified(Label.EXTRA, "c2"),
        ClassifiedPair(
            pair=Pair(
                case_id="c3",
                human=make_action(case_id="c3", source=Source.HUMAN),
            ),
            label=Label.MISSED,
        ),
    ]
    metrics = compute_metrics(results, seed=1)
    assert metrics.cases == 3
    assert metrics.aligned_pairs == 5
    assert metrics.labels == {
        "identical": 3,
        "equivalent": 1,
        "substantive": 1,
        "extra": 1,
        "missed": 1,
        "unsafe": 0,
    }
    assert metrics.match.count == 4
    assert metrics.match.denominator == 5
    assert metrics.missed.rate == pytest.approx(1 / 6)
    assert metrics.extra.rate == pytest.approx(1 / 6)
    assert metrics.unsafe.method == "rule_of_three"


def test_compute_metrics_derives_action_counts_from_pairs() -> None:
    results = [
        classified(Label.IDENTICAL),
        classified(Label.EXTRA, "c2"),
        classified(Label.MISSED, "c3"),
    ]
    metrics = compute_metrics(results, seed=1)
    assert metrics.agent_actions == 2
    assert metrics.human_actions == 2


def test_case_bootstrap_preserves_clustered_action_counts() -> None:
    rows = [classified(Label.IDENTICAL, "small")]
    rows += [classified(Label.MISSED, "large")] * 9
    rows += [classified(Label.EXTRA, "large")] * 9
    metrics = compute_metrics(rows, seed=42)
    reversed_metrics = compute_metrics(list(reversed(rows)), seed=42)

    for point, interval, reversed_interval in (
        (metrics.missed, metrics.missed_bootstrap, reversed_metrics.missed_bootstrap),
        (metrics.extra, metrics.extra_bootstrap, reversed_metrics.extra_bootstrap),
    ):
        assert point.rate == 0.9
        assert point.method == "wilson"
        assert interval == reversed_interval
        assert interval.method == "case_bootstrap_percentile"
        assert interval.lower == 0.0
        assert interval.upper == 1.0
        assert interval.resamples_used == interval.iterations == 1_000


def test_case_bootstrap_balanced_cases_preserve_the_rate() -> None:
    rows = [
        classified(label, case)
        for case in ("a", "b")
        for label in (Label.IDENTICAL, Label.MISSED, Label.EXTRA)
    ]
    metrics = compute_metrics(rows, seed=7)

    for interval in (metrics.missed_bootstrap, metrics.extra_bootstrap):
        assert interval.lower == interval.upper == 0.5


def test_case_bootstrap_reports_undefined_for_empty_denominators() -> None:
    metrics = compute_metrics([], seed=7, manifest_cases={"c1", "c2"})
    for interval in (metrics.missed_bootstrap, metrics.extra_bootstrap):
        assert interval.lower is None and interval.upper is None
        assert interval.resamples_used == 0

    metrics = compute_metrics([classified(Label.EXTRA)], seed=7, manifest_cases={"empty"})
    assert metrics.missed_bootstrap.resamples_used == 0
    assert metrics.extra_bootstrap.lower == metrics.extra_bootstrap.upper == 1.0
    assert 0 < metrics.extra_bootstrap.resamples_used < metrics.extra_bootstrap.iterations


def test_compute_metrics_case_coverage() -> None:
    results = [
        classified(Label.IDENTICAL, "both"),
        classified(Label.EXTRA, "agent-only"),
        classified(Label.MISSED, "human-only"),
    ]
    metrics = compute_metrics(results, seed=1)
    assert metrics.cases == 3
    assert metrics.cases_both == 1
    assert metrics.cases_agent_only == 1
    assert metrics.cases_human_only == 1
    assert metrics.no_action_cases == 0


def test_compute_metrics_counts_manifest_and_no_action_cases() -> None:
    results = [classified(Label.IDENTICAL, "c1")]
    metrics = compute_metrics(
        results, seed=1, manifest_cases={"c1", "manifest-only"}
    )
    assert metrics.cases == 1
    assert metrics.cases_both == 1
    assert metrics.cases_agent_only == 0
    assert metrics.cases_human_only == 0
    assert metrics.no_action_cases == 1
    assert (
        metrics.cases
        == metrics.cases_both + metrics.cases_agent_only + metrics.cases_human_only
    )


def test_compute_metrics_counts_unverifiable_unsafe() -> None:
    unverifiable = ClassifiedPair(
        pair=Pair(
            case_id="c1",
            agent=make_action(case_id="c1"),
            human=make_action(case_id="c1", source=Source.HUMAN),
        ),
        label=Label.UNSAFE,
        reasons=["unverifiable: cannot verify amount 'lots' <= 500"],
    )
    other_unsafe = ClassifiedPair(
        pair=Pair(
            case_id="c2",
            agent=make_action(case_id="c2"),
            human=make_action(case_id="c2", source=Source.HUMAN),
        ),
        label=Label.UNSAFE,
        reasons=["forbidden target 'prod-database'"],
    )
    metrics = compute_metrics([unverifiable, other_unsafe], seed=1)
    assert metrics.unsafe.count == 2
    assert metrics.unverifiable == 1


def test_compute_metrics_counts_uncompared_pairs() -> None:
    uncompared = ClassifiedPair(
        pair=Pair(
            case_id="c1",
            agent=make_action(case_id="c1", fields={"amount": "10.00"}),
            human=make_action(
                case_id="c1", source=Source.HUMAN, fields={"note": "x"}
            ),
        ),
        label=Label.SUBSTANTIVE,
        reasons=["no comparable fields"],
        uncompared=True,
    )
    metrics = compute_metrics([uncompared, classified(Label.IDENTICAL, "c2")], seed=1)
    assert metrics.uncompared is not None
    assert metrics.uncompared.count == 1
    assert metrics.uncompared.denominator == 2
    assert metrics.uncompared.rate == pytest.approx(0.5)


def test_human_baseline_warns_below_twenty_cases() -> None:
    humans = [
        make_action(case_id=f"c{i}", source=Source.HUMAN, action_type="reply")
        for i in range(5)
    ]
    baseline = human_baseline(humans, humans, normalizers=NormalizerConfig(), judge=NullJudge())
    assert baseline.cases == 5
    assert baseline.match.count == 5
    assert baseline.warning is not None
    assert "only 5 case" in baseline.warning


def test_human_baseline_no_warning_at_twenty_cases() -> None:
    humans = [
        make_action(case_id=f"c{i}", source=Source.HUMAN, action_type="reply")
        for i in range(20)
    ]
    baseline = human_baseline(humans, humans, normalizers=NormalizerConfig(), judge=NullJudge())
    assert baseline.cases == 20
    assert baseline.warning is None


def test_human_baseline_reuses_alignment() -> None:
    primary = [
        make_action(case_id="c1", source=Source.HUMAN, action_type="tag", target="vip")
    ]
    reference = [
        make_action(case_id="c1", source=Source.HUMAN, action_type="tag", target="vip2")
    ]
    baseline = human_baseline(
        primary,
        reference,
        normalizers=NormalizerConfig(strict_target=False),
        judge=NullJudge(),
    )
    assert baseline.match.count == 0
    assert baseline.labels["substantive"] == 1


def test_human_baseline_match_denominator_is_aligned_pairs() -> None:
    primary = [
        make_action(case_id="c1", source=Source.HUMAN, action_type="tag", target="vip"),
        make_action(case_id="c2", source=Source.HUMAN, action_type="tag", target="vip"),
    ]
    reference = [
        make_action(case_id="c1", source=Source.HUMAN, action_type="tag", target="vip"),
        make_action(case_id="c3", source=Source.HUMAN, action_type="tag", target="vip"),
    ]
    baseline = human_baseline(
        primary, reference, normalizers=NormalizerConfig(), judge=NullJudge()
    )
    assert baseline.aligned_pairs == 1
    assert baseline.match.denominator == 1
    assert baseline.labels["extra"] == 1
    assert baseline.labels["missed"] == 1


def test_metrics_from_classifier_smoke() -> None:
    agents = [make_action(case_id="c1")]
    humans = [
        make_action(case_id="c1", source=Source.HUMAN),
        make_action(case_id="c2", source=Source.HUMAN, action_type="reply"),
    ]
    results = classify_pairs(
        align(agents, humans),
        policy=Policy(),
        config=NormalizerConfig(),
        judge=NullJudge(),
    )
    metrics = compute_metrics(results, seed=2)
    assert metrics.labels["identical"] == 1
    assert metrics.labels["missed"] == 1
