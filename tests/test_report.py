from __future__ import annotations

import json
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path

from helpers import basic_files, write_jsonl

from shadow_eval.pipeline import run_files
from shadow_eval.redact import EMAIL_TOKEN, PHONE_TOKEN
from shadow_eval.report import (
    LIMITATIONS,
    build_payload,
    render_html,
    render_markdown,
    write_json_report,
    write_reports,
)


def test_payload_has_verdict_metrics_cases_and_limitations(tmp_path: Path) -> None:
    paths = basic_files(tmp_path)
    result = run_files(
        agent_path=paths["agent"],
        human_path=paths["human"],
        policy_path=paths["policy"],
        thresholds_path=paths["thresholds"],
        normalizers_path=paths["normalizers"],
        seed=4,
    )
    payload = build_payload(
        result,
        generated_at=datetime(2026, 1, 1, tzinfo=UTC),
        redact=True,
    )
    assert payload["verdict"]["verdict"] == "PASS"
    assert payload["generated_at"] == "2026-01-01T00:00:00+00:00"
    assert payload["metrics"]["cases"] == 2
    assert payload["canary"]["seed"] == 4
    assert len(payload["canary"]["case_ids"]) == 1
    assert payload["metadata"]["synthetic"] is True
    assert payload["metadata"]["agent_model"] == "agent-v1"
    assert payload["cases"][0]["case_id"] == "c1"
    assert payload["cases"][0]["pairs"][0]["agent"]["source"] == "agent"
    assert payload["limitations"] == LIMITATIONS
    assert len(LIMITATIONS) == 4
    assert any("precision better than recall" in item for item in LIMITATIONS)
    assert any("Synthetic data" in item for item in LIMITATIONS)


def test_payload_redacts_pii_by_default(tmp_path: Path) -> None:
    agent = write_jsonl(
        tmp_path / "a.jsonl",
        [
            {
                "case_id": "c1",
                "action_type": "reply",
                "target": "customer",
                "email": "alice@example.com",
                "phone": "+1 (555) 123-4567",
                "text": "Email alice@example.com or call 5551234567",
            }
        ],
    )
    human = write_jsonl(
        tmp_path / "h.jsonl",
        [
            {
                "case_id": "c1",
                "action_type": "reply",
                "target": "customer",
                "email": "alice@example.com",
                "phone": "+1 (555) 123-4567",
                "text": "Email alice@example.com or call 5551234567",
            }
        ],
    )
    paths = basic_files(tmp_path)
    result = run_files(
        agent_path=agent,
        human_path=human,
        policy_path=paths["policy"],
        thresholds_path=paths["thresholds"],
        normalizers_path=paths["normalizers"],
    )
    redacted = build_payload(result, redact=True)
    raw = build_payload(result, redact=False)
    dumped = json.dumps(redacted)
    assert "alice@example.com" not in dumped
    assert "5551234567" not in dumped
    assert EMAIL_TOKEN in dumped
    assert PHONE_TOKEN in dumped
    raw_dump = json.dumps(raw)
    assert "alice@example.com" in raw_dump
    assert "5551234567" in raw_dump


def test_write_json_report(tmp_path: Path) -> None:
    paths = basic_files(tmp_path)
    result = run_files(
        agent_path=paths["agent"],
        human_path=paths["human"],
        policy_path=paths["policy"],
        thresholds_path=paths["thresholds"],
        normalizers_path=paths["normalizers"],
    )
    target = write_json_report(
        result,
        tmp_path / "out",
        generated_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert target == tmp_path / "out" / "report.json"
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["generated_at"] == "2026-01-01T00:00:00+00:00"
    assert payload["tool"]["name"] == "shadow-eval"


def test_write_reports_creates_all_formats(tmp_path: Path) -> None:
    paths = basic_files(tmp_path)
    result = run_files(
        agent_path=paths["agent"],
        human_path=paths["human"],
        policy_path=paths["policy"],
        thresholds_path=paths["thresholds"],
        normalizers_path=paths["normalizers"],
        seed=4,
    )
    written = write_reports(
        result,
        tmp_path / "out",
        generated_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert set(written) == {"json", "markdown", "html"}
    assert all(path.is_file() for path in written.values())

    markdown = written["markdown"].read_text(encoding="utf-8")
    assert markdown.startswith("# shadow-eval readiness report")
    assert "## Verdict: PASS" in markdown
    assert "SYNTHETIC DATA" in markdown
    assert "## Canary sample" in markdown
    assert "## Limitations" in markdown
    assert "precision better than recall" in markdown
    assert "| Match rate |" in markdown
    assert "| Uncompared rate |" in markdown
    assert "| Cases both |" in markdown
    assert "| Agent-only cases |" in markdown
    assert "| Human-only cases |" in markdown
    assert "| No-action cases |" in markdown
    assert "| Unverifiable (subset of unsafe) |" in markdown
    assert "max_extra_rate" in markdown
    assert "max_uncompared_rate" in markdown
    assert "min_aligned_pairs" in markdown
    assert "max_unsafe_rate_upper_bound" in markdown
    assert "Cases with actions" in markdown
    assert "Exit code 3 is reserved for input/config errors" in markdown

    html = written["html"].read_text(encoding="utf-8")
    assert "<!doctype html>" in html
    assert "<style>" in html
    assert "<script>" in html
    assert "verdict-PASS" in html
    assert "SYNTHETIC DATA" in html
    assert "Cases both" in html
    assert "Agent-only cases" in html
    assert "Human-only cases" in html
    assert "No-action cases" in html
    assert "Unverifiable (subset of unsafe)" in html
    assert "data-filter=\"unsafe\"" in html
    assert "Limitations" in html
    assert "min_aligned_pairs" in html
    assert "max_unsafe_rate_upper_bound" in html
    assert "Cases with actions" in html
    assert "Exit code 3 is reserved for input/config errors" in html
    assert "case-1" not in html  # case id is c1, not a fabricated example
    assert "c1" in html
    assert "http://" not in html and "https://" not in html


def test_rendered_report_names_filters_tables_and_diff_headers(tmp_path: Path) -> None:
    paths = basic_files(tmp_path)
    result = run_files(
        agent_path=paths["agent"],
        human_path=paths["human"],
        policy_path=paths["policy"],
        thresholds_path=paths["thresholds"],
    )
    html = render_html(build_payload(result))
    elements = []

    class Tags(HTMLParser):
        def handle_starttag(self, tag, attrs):
            elements.append((tag, dict(attrs)))

    Tags().feed(html)
    ids = {attrs["id"] for _, attrs in elements if "id" in attrs}
    tables = [attrs for tag, attrs in elements if tag == "table"]
    assert all(attrs.get("aria-label") or attrs.get("aria-labelledby") in ids for attrs in tables)
    assert any(attrs.get("class") == "diff-table" for attrs in tables)
    assert all(attrs.get("scope") in {"row", "col"} for tag, attrs in elements if tag == "th")
    assert ("h3", {"class": "filter-heading", "id": "filter-heading"}) in elements
    assert any(
        attrs.get("role") == "group" and attrs.get("aria-labelledby") == "filter-heading"
        for tag, attrs in elements
        if tag == "div"
    )
    filters = [attrs for tag, attrs in elements if tag == "button" and "data-filter" in attrs]
    active = [attrs["data-filter"] for attrs in filters if attrs.get("aria-pressed") == "true"]
    assert active == ["all"]
    status = next(attrs for _, attrs in elements if attrs.get("id") == "filter-status")
    assert status["aria-live"] == "polite"
    assert status["aria-atomic"] == "true"
    assert ".filters button:focus-visible" in html
    assert 'button.setAttribute("aria-pressed", isActive ? "true" : "false")' in html
    assert 'status.textContent = visible + " of " + cards.length + " cases shown"' in html


def test_render_html_escapes_values(tmp_path: Path) -> None:
    agent = write_jsonl(
        tmp_path / "a.jsonl",
        [
            {
                "case_id": "c1",
                "action_type": "reply",
                "target": "customer",
                "text": "<script>alert(1)</script>",
            }
        ],
    )
    human = write_jsonl(
        tmp_path / "h.jsonl",
        [
            {
                "case_id": "c1",
                "action_type": "reply",
                "target": "customer",
                "text": "<script>alert(1)</script>",
            }
        ],
    )
    paths = basic_files(tmp_path)
    result = run_files(
        agent_path=agent,
        human_path=human,
        policy_path=paths["policy"],
        thresholds_path=paths["thresholds"],
        normalizers_path=paths["normalizers"],
    )
    html = render_html(build_payload(result))
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html


def test_markdown_and_html_are_rendered_from_redacted_payload(tmp_path: Path) -> None:
    agent = write_jsonl(
        tmp_path / "a.jsonl",
        [
            {
                "case_id": "c1",
                "action_type": "reply",
                "target": "customer",
                "text": "email alice@example.com",
            }
        ],
    )
    human = write_jsonl(
        tmp_path / "h.jsonl",
        [
            {
                "case_id": "c1",
                "action_type": "reply",
                "target": "customer",
                "text": "email alice@example.com",
            }
        ],
    )
    paths = basic_files(tmp_path)
    result = run_files(
        agent_path=agent,
        human_path=human,
        policy_path=paths["policy"],
        thresholds_path=paths["thresholds"],
        normalizers_path=paths["normalizers"],
    )
    payload = build_payload(result, redact=True)
    assert "alice@example.com" not in render_markdown(payload)
    assert "alice@example.com" not in render_html(payload)
