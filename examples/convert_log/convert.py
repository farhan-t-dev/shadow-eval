"""Convert the synthetic proposal log format in proposals.json to agent JSONL."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    log = json.loads(args.log.read_text(encoding="utf-8"))
    records = []
    if "metadata" in log:
        records.append({**log["metadata"], "_type": "metadata"})
    for proposal in log["proposals"]:
        fields = proposal.get("arguments", {})
        if not isinstance(fields, dict) or any(
            isinstance(v, (dict, list)) for v in fields.values()
        ):
            parser.error("arguments must be an object with scalar values")
        action = {
            "case_id": proposal["case"],
            "action_type": proposal["tool"],
            "target": proposal["resource"],
            "fields": fields,
        }
        if "time" in proposal:
            action["timestamp"] = proposal["time"]
        records.append(action)
    with args.output.open("x", encoding="utf-8") as stream:
        for record in records:
            print(json.dumps(record, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    main()
