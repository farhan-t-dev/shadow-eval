# CI gating

`shadow-eval run` can gate a CI job: it exits with a code that matches
the readiness verdict, so a normal workflow step passes or fails the
job without any extra scripting.

| Exit code | Verdict | Meaning |
| --- | --- | --- |
| 0 | `PASS` | the agent looks ready |
| 1 | `FAIL` | the agent does not look ready yet |
| 2 | `INSUFFICIENT_DATA` | not enough data to decide |
| 3 | error | the input or config could not be read |

## GitHub Actions example

```yaml
name: shadow-eval

on:
  pull_request:

jobs:
  shadow-eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
      - run: uv sync
      - run: >
          uv run shadow-eval run
          --agent agent.jsonl
          --human human.jsonl
          --policy policy.yaml
          --thresholds thresholds.yaml
          --out report/
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: shadow-eval-report
          path: report/
```

Replace the file names with your own agent and human traces, policy,
and thresholds. The step fails the job on `FAIL` (exit 1), on
`INSUFFICIENT_DATA` (exit 2), and on input or config errors (exit 3), and
passes only on `PASS` (exit 0). The upload step runs either way, so the
report is available even when the gate fails.

## Notes

- Keep the traces, policy, and thresholds in the repo so the gate is
  reproducible for every pull request.
- If `INSUFFICIENT_DATA` should not block merges yet, add
  `continue-on-error: true` to the step while you collect more data,
  and remove it once the traces are big enough.
