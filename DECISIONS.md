# Decisions

Each entry is a decision plus a one-line reason. Unverified external details
are called out rather than presented as fact.

## Foundation

- Python 3.11+ with `StrEnum` for typed string enums — removes boilerplate and stays within the stated floor.
- `src/shadow_eval` layout with hatchling — standard packaging and editable installs via `uv sync`.
- Pydantic v2 models for actions, configs, metrics and reports — validation at input boundaries plus JSON serialisation.
- `Action.fields` accepts scalars only — nested payloads stay in `raw` so comparisons and redaction remain predictable.
- JSONL metadata is a line with `"_type": "metadata"` — no sidecar needed for the common format, and it can carry `synthetic`/`agent_model`.
- Explicit JSONL field maps reject missing paths and destination collisions so a configured comparison cannot silently omit or replace a field.
- CSV metadata uses `<file>.meta.json` — CSV has no natural metadata row.
- Unknown scalar top-level JSONL/CSV keys become fields; an explicit `fields` object wins — accommodates flat exports without hiding data.
- A record whose declared `source` conflicts with the adapter side is rejected — mixing sides silently would corrupt alignment.
- Phone normalisation keeps digits only — avoids guessing country prefixes or local/international equivalence.
- Date normalisation accepts ISO plus `YYYY/MM/DD`, `DD-MM-YYYY`, `DD/MM/YYYY`, `MM/DD/YYYY`, preferring day-first for slash dates — documented ambiguity is better than silent locale guessing.
- Currency normalisation assumes dot decimals and strips symbols/commas — no locale-specific decimal-comma guessing.
- Unknown fields default to the `text` normaliser; field rules are configurable in YAML — safe default while allowing per-field control.
- Bangla, Arabic-Indic and extended Arabic-Indic digits are converted in every normaliser — required by the spec and cheap to apply centrally.
- The Foreguard adapter is explicitly experimental: its ledger format is unverified, it requires `--case-id-field` or a case map, and it warns on every load — the spec forbids guessing silently. Field-name candidates are labelled as guesses in code and docs.
- `uv.lock` is committed — reproducible test and demo runs.

## Later milestones

- Unsafe rate denominator is the number of agent actions evaluated — safety rules apply per action, and the rule-of-three needs an exposure count.
- `FAIL` takes precedence over `INSUFFICIENT_DATA`, while all reasons are still listed; interval-straddling and undefined metrics map to `INSUFFICIENT_DATA` — small samples make pass/fail claims untrustworthy.
- Free-text differences with `NullJudge` are labelled `substantive` with `unjudged: true` — the required label set has no separate "unjudged" label, and they must not count as matches.
- A deterministic `DemoJudge` is used only by the synthetic demo — the demo needs an offline judge to exercise `equivalent`; it is documented as demo-only, not a general judge.
- `shadow-eval demo` exits 0 after writing reports even when the demo verdict is `FAIL` — generation succeeded, and the failing verdict is the point of the demo.
- The demo generator lives in `shadow_eval.demo` with a thin `examples/helpdesk/generate.py` wrapper — the installed CLI and the examples tree share one seeded implementation.
- Reports redact emails and phone-like strings (7+ digits) by default, including raw records — prevents accidental PII leakage; `--no-redact` is explicit.
- Markdown and HTML are rendered from the same redacted JSON payload — one source of truth prevents reports from disagreeing.
- ISO dates and ISO datetimes are exempt from phone redaction — avoids treating timestamps as phone numbers.
- The CSV `canary` export is deferred to the issue tracker rather than added here — keeps the report contract at three documented files for now.
- Human-human baseline treats the first human log as the "agent" side and the second as the reference — reuses the same aligner and classifier without a second code path.
- Human-human baseline does not apply the safety policy — the baseline measures human agreement, not policy compliance.
- Baseline match rate uses aligned pairs as the denominator, matching the primary match metric — extras and misses are not agreement opportunities.
- Canary selection sorts case ids, uses `math.ceil(5%)` with a minimum of one, and records the seed — deterministic and reproducible.
- Baseline warnings trigger below 20 cases — a fixed, documented heuristic matching the spec's warning requirement.
- Unsafe policy lists are compared after the same identifier normalisation as action types/targets — avoids case/whitespace false negatives.
- Protect ISO spans before scanning remaining text, and preserve two-decimal amounts — avoids adjacent-date phone leakage and ordinary amount false positives; numeric identifiers remain ambiguous.
- Missed and extra rates include seeded case-bootstrap intervals to preserve within-case dependence while retaining the Wilson fields.
- `report.json` contract is defined by Pydantic `ReportPayload` (`src/shadow_eval/report_schema.py`) and exported to `docs/report.schema.json` — reuses existing Pydantic v2 dependency with zero new packages, stays strict (`extra="forbid"`, exact `schema_version` literal), keeps the published JSON Schema and sample payloads checked in tests (not runtime-validated), and avoids hand-maintained schema drift.
- Per-reviewer YAML keeps each export format and mapping together while preserving existing CLI flags.
- Ship the starter YAML as package resources so `init` works offline from a wheel without a repository checkout.
- `compare` exits 0 for a successful descriptive diff and 3 for report/input errors — a changed verdict is evidence to inspect, not a newly evaluated gating result.
