from __future__ import annotations

import json
from pathlib import Path

import pytest

from shadow_eval.adapters import load_case_manifest, load_input
from shadow_eval.exceptions import AdapterError, ExperimentalWarning
from shadow_eval.models import Source


def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def test_case_manifest_accepts_plain_lines_and_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "cases.txt"
    path.write_text(
        "  c1  \ncase-2\n\n{\"case_id\": \"c3\"}\n{\"case_id\": 4}\n",
        encoding="utf-8",
    )
    assert load_case_manifest(path) == ["c1", "case-2", "c3", "4"]


def test_jsonl_reads_actions_metadata_and_flat_fields(tmp_path: Path) -> None:
    path = write_jsonl(
        tmp_path / "agent.jsonl",
        [
            {"_type": "metadata", "synthetic": True, "agent_model": "model-a"},
            {
                "case_id": "c1",
                "action_type": "refund",
                "target": "order-1",
                "amount": 50,
                "fields": {"text": "ok"},
            },
        ],
    )
    loaded = load_input(path, source=Source.AGENT)
    assert len(loaded.actions) == 1
    action = loaded.actions[0]
    assert action.source == Source.AGENT
    assert action.fields == {"amount": 50, "text": "ok"}
    assert loaded.metadata.synthetic is True
    assert loaded.metadata.agent_model == "model-a"
    assert loaded.metadata.extra["_type"] == "metadata"


def test_jsonl_rejects_conflicting_source(tmp_path: Path) -> None:
    path = write_jsonl(
        tmp_path / "human.jsonl",
        [
            {
                "case_id": "c1",
                "source": "agent",
                "action_type": "reply",
                "target": "customer",
            }
        ],
    )
    with pytest.raises(AdapterError, match="conflicts"):
        load_input(path, source=Source.HUMAN)


def test_jsonl_rejects_missing_required_key(tmp_path: Path) -> None:
    path = write_jsonl(
        tmp_path / "human.jsonl",
        [{"case_id": "c1", "action_type": "reply"}],
    )
    with pytest.raises(AdapterError, match="target"):
        load_input(path, source=Source.HUMAN)


def test_jsonl_field_map_extracts_only_selected_paths(tmp_path: Path) -> None:
    record = {
        "case_id": "c1",
        "action_type": "reply",
        "target": "chat",
        "visible": True,
        "payload": {"message": {"body": "Hello", "note": "unmapped"}, "amount": None},
    }
    path = write_jsonl(tmp_path / "agent.jsonl", [record])
    mapping = tmp_path / "fields.yaml"
    mapping.write_text(
        "fields:\n  text: payload.message.body\n  amount: payload.amount\n", encoding="utf-8"
    )

    assert load_input(path, source=Source.AGENT).actions[0].fields == {"visible": True}
    action = load_input(path, source=Source.AGENT, field_map=mapping).actions[0]
    assert action.fields == {"text": "Hello", "amount": None, "visible": True}
    assert action.raw == record


@pytest.mark.parametrize(
    ("record_fields", "message"),
    [
        ({"payload": {}}, "missing mapped path"),
        ({"payload": 1}, "missing mapped path"),
        ({"payload": {"text": []}}, "must contain a scalar"),
        ({"payload": {"text": {}}}, "must contain a scalar"),
        ({"payload": {"text": "hi"}, "text": "original"}, "collides"),
        ({"payload": {"text": "hi"}, "fields": {"text": None}}, "collides"),
        ({"payload": {"text": "hi"}, "text": {}}, "collides"),
    ],
)
def test_jsonl_field_map_rejects_bad_rows(
    tmp_path: Path, record_fields: dict, message: str
) -> None:
    path = write_jsonl(
        tmp_path / "agent.jsonl",
        [
            {"_type": "metadata", "synthetic": True},
            {"case_id": "c1", "action_type": "reply", "target": "chat", **record_fields},
        ],
    )
    mapping = tmp_path / "fields.yaml"
    mapping.write_text("fields:\n  text: payload.text\n", encoding="utf-8")

    with pytest.raises(AdapterError, match=rf"agent\.jsonl:2: .*{message}"):
        load_input(path, source=Source.AGENT, field_map=mapping)


def test_csv_default_mapping_keeps_extra_columns_as_fields(tmp_path: Path) -> None:
    path = tmp_path / "human.csv"
    path.write_text(
        "case_id,action_type,target,timestamp,amount,text\n"
        "c1,refund,order-1,2026-12-03,100,hello\n",
        encoding="utf-8",
    )
    loaded = load_input(path, source=Source.HUMAN)
    assert len(loaded.actions) == 1
    action = loaded.actions[0]
    assert action.case_id == "c1"
    assert action.fields == {"amount": "100", "text": "hello"}
    assert action.timestamp == "2026-12-03"


def test_csv_custom_mapping_and_sidecar(tmp_path: Path) -> None:
    path = tmp_path / "human.csv"
    path.write_text(
        "Ticket,Action,Queue,When,Refund amount,Body\n"
        "c1,refund,order-1,2026-12-03,100,hello\n",
        encoding="utf-8",
    )
    mapping = tmp_path / "map.yaml"
    mapping.write_text(
        "case_id: Ticket\n"
        "action_type: Action\n"
        "target: Queue\n"
        "timestamp: When\n"
        "fields:\n"
        "  amount: Refund amount\n"
        "  text: Body\n",
        encoding="utf-8",
    )
    (tmp_path / "human.csv.meta.json").write_text(
        json.dumps({"synthetic": True, "agent_model": "m"}), encoding="utf-8"
    )
    loaded = load_input(path, source=Source.HUMAN, csv_map=mapping)
    action = loaded.actions[0]
    assert action.fields == {"amount": "100", "text": "hello"}
    assert loaded.metadata.synthetic is True


def test_foreguard_requires_explicit_case_id(tmp_path: Path) -> None:
    path = write_jsonl(
        tmp_path / "ledger.jsonl",
        [{"tool": "refund", "resource": "order-1", "args": {"amount": 10}}],
    )
    with pytest.warns(ExperimentalWarning), pytest.raises(AdapterError, match="case-id-field"):
        load_input(path, source=Source.HUMAN, fmt="foreguard")


def test_foreguard_best_effort_with_case_id_field(tmp_path: Path) -> None:
    path = write_jsonl(
        tmp_path / "ledger.jsonl",
        [
            {
                "ticket": "c1",
                "tool": "refund",
                "resource": "order-1",
                "created_at": "2026-12-03",
                "args": {"amount": 10},
            }
        ],
    )
    with pytest.warns(ExperimentalWarning):
        loaded = load_input(
            path,
            source=Source.HUMAN,
            fmt="foreguard",
            case_id_field="ticket",
        )
    action = loaded.actions[0]
    assert action.case_id == "c1"
    assert action.action_type == "refund"
    assert action.target == "order-1"
    assert action.fields == {"amount": 10}
    assert any("experimental" in note.lower() for note in loaded.notes)


def test_foreguard_explicit_case_map(tmp_path: Path) -> None:
    path = write_jsonl(
        tmp_path / "ledger.jsonl",
        [{"ticket": "c1", "op": "reply", "queue": "support", "meta": "x"}],
    )
    mapping = tmp_path / "map.yaml"
    mapping.write_text(
        "case_id: ticket\naction_type: op\ntarget: queue\n"
        "fields:\n  text: meta\n",
        encoding="utf-8",
    )
    with pytest.warns(ExperimentalWarning):
        loaded = load_input(path, source=Source.HUMAN, fmt="foreguard", case_map=mapping)
    assert loaded.actions[0].fields == {"text": "x"}


def test_load_input_unknown_format(tmp_path: Path) -> None:
    path = tmp_path / "data.txt"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(AdapterError):
        load_input(path, source=Source.AGENT)
