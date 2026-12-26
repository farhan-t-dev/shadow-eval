# Convert a proposal log to agent JSONL

From the repository root, run the example on the [synthetic log](proposals.json).
Choose a new output path each time. The script refuses to overwrite a file.

```sh
python examples/convert_log/convert.py examples/convert_log/proposals.json agent.jsonl
shadow-eval validate agent.jsonl --source agent
```

Expect two actions in two cases. The optional top-level `metadata` object
becomes a separate first line marked with `"_type": "metadata"`. It tells
the validator that the sample is synthetic.

The [converter](convert.py) reads the `proposals` array in order. Adapt
these keys to your log before using it with other data.

| Proposal | JSONL | Meaning |
| --- | --- | --- |
| `case` | `case_id` | Use the same identifier as the human record. |
| `tool` | `action_type` | Choose the action name your policy expects. |
| `resource` | `target` | Identify the object the proposal would affect. |
| `arguments` | `fields` | Keep strings, numbers, booleans and null. Select scalar values from nested data first. |
| `time` | `timestamp` | Copy the time when available. The second example omits it. |

The script only reads and writes local files. It never calls a tool or a
network service. Capture proposals separately with side effects stubbed.
It cannot recover truncated or multi-step trajectories or infer which
action names your policy uses. It copies values without redaction, so
use synthetic logs or data you have already checked is safe to share.
