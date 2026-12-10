"""Generic JSONL adapter.

Each non-empty line is one JSON object. A metadata line is an object with
``"_type": "metadata"``; its keys are merged into the file's metadata. Action
objects require ``case_id``, ``action_type`` and ``target``. Scalar top-level
keys beyond the envelope become fields, and an explicit ``fields`` object is
merged on top.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from shadow_eval.adapters.common import ACTION_KEYS, metadata_from_dict, parse_scalar_fields
from shadow_eval.exceptions import AdapterError
from shadow_eval.models import Action, InputMetadata, LoadedInput, Source


def _read_field_map(path: str | Path) -> dict[str, str]:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise AdapterError(f"cannot read JSONL field map {path}: {exc}") from exc
    if (
        not isinstance(data, dict)
        or set(data) != {"fields"}
        or not isinstance(data["fields"], dict)
    ):
        raise AdapterError(f"JSONL field map {path} must contain a 'fields' mapping")

    fields = data["fields"]
    for name, dotted_path in fields.items():
        if not isinstance(name, str) or not name.strip():
            raise AdapterError(
                f"JSONL field map {path}: destination names must be non-empty strings"
            )
        if not isinstance(dotted_path, str) or not all(
            part.strip() for part in dotted_path.split(".")
        ):
            raise AdapterError(f"JSONL field map {path}: {name!r} must map to a non-empty path")
    return fields


def _apply_field_map(
    record: dict[str, Any], fields: dict[str, Any], mapping: dict[str, str], location: str
) -> None:
    for name, dotted_path in mapping.items():
        if name in record or name in fields or name in ACTION_KEYS:
            raise AdapterError(f"{location}: mapped field {name!r} collides with an existing key")
        value: Any = record
        for key in dotted_path.split("."):
            if not isinstance(value, dict) or key not in value:
                raise AdapterError(f"{location}: missing mapped path {dotted_path!r} for {name!r}")
            value = value[key]
        if value is not None and not isinstance(value, (str, int, float, bool)):
            raise AdapterError(f"{location}: mapped path {dotted_path!r} must contain a scalar")
        fields[name] = value


def _metadata_merge(target: InputMetadata, incoming: InputMetadata) -> InputMetadata:
    return InputMetadata(
        synthetic=target.synthetic or incoming.synthetic,
        agent_model=target.agent_model or incoming.agent_model,
        dataset=target.dataset or incoming.dataset,
        extra={**target.extra, **incoming.extra},
    )


def _action_from_record(
    record: dict[str, Any], source: Source, location: str, field_map: dict[str, str]
) -> Action:
    missing = [key for key in ("case_id", "action_type", "target") if key not in record]
    if missing:
        raise AdapterError(f"{location}: missing required key(s): {', '.join(missing)}")
    declared_source = record.get("source")
    if declared_source is not None and declared_source != source.value:
        raise AdapterError(
            f"{location}: record source {declared_source!r} conflicts with "
            f"the {source.value!r} side"
        )
    try:
        fields = parse_scalar_fields(record)
        _apply_field_map(record, fields, field_map, location)
        return Action(
            case_id=record["case_id"],
            source=source,
            action_type=record["action_type"],
            target=record["target"],
            fields=fields,
            timestamp=record.get("timestamp"),
            raw=record,
        )
    except (ValueError, TypeError) as exc:
        raise AdapterError(f"{location}: {exc}") from exc


def load_jsonl(
    path: str | Path, *, source: Source, field_map: str | Path | None = None
) -> LoadedInput:
    file_path = Path(path)
    mapping = _read_field_map(field_map) if field_map is not None else {}
    try:
        lines = file_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise AdapterError(f"cannot read {file_path}: {exc}") from exc

    actions: list[Action] = []
    metadata = InputMetadata()
    metadata_lines = 0
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AdapterError(f"{file_path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(record, dict):
            raise AdapterError(f"{file_path}:{line_no}: each line must be a JSON object")
        if record.get("_type") == "metadata":
            metadata = _metadata_merge(metadata, metadata_from_dict(record))
            metadata_lines += 1
            continue
        actions.append(_action_from_record(record, source, f"{file_path}:{line_no}", mapping))

    notes = []
    if metadata_lines:
        notes.append(f"read {metadata_lines} metadata line(s) from {file_path.name}")
    return LoadedInput(
        actions=actions,
        metadata=metadata,
        notes=notes,
        source_path=str(file_path),
    )
