"""Best-effort PII redaction for reports.

Redaction is applied to every string in the report payload, including raw input
records when they are present. It is a safety net, not a guarantee: unusual
formats can evade pattern matching.
"""

from __future__ import annotations

import re
from typing import Any

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_CANDIDATE_RE = re.compile(
    r"(?<!\w)(?P<core>\+?(?:\(\d+\)|\d)[\d \t().-]{5,}\d)(?!\w)"
    r"(?:[ \t]*(?:ext\.?|x|#)[ \t]*\d{1,8}(?!\w))?",
    re.IGNORECASE,
)
DECIMAL_AMOUNT_RE = re.compile(r"\d+\.\d{2}")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ISO_DATETIME_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}"
    r"(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
)
DIGITS_RE = re.compile(r"\D")

EMAIL_TOKEN = "[REDACTED_EMAIL]"
PHONE_TOKEN = "[REDACTED_PHONE]"


def _replace_phone(match: re.Match[str]) -> str:
    core = match.group("core")
    digits = DIGITS_RE.sub("", core)
    if len(digits) < 7 or len(digits) > 15:
        return match.group(0)
    if ISO_DATE_RE.fullmatch(core) or DECIMAL_AMOUNT_RE.fullmatch(core):
        return match.group(0)
    return PHONE_TOKEN


def redact_text(value: str) -> str:
    without_email = EMAIL_RE.sub(EMAIL_TOKEN, value)
    parts = []
    cursor = 0
    # Process only the gaps so a protected date cannot hide a nearby phone.
    for match in ISO_DATETIME_RE.finditer(without_email):
        parts.append(PHONE_CANDIDATE_RE.sub(_replace_phone, without_email[cursor:match.start()]))
        parts.append(match.group(0))
        cursor = match.end()
    parts.append(PHONE_CANDIDATE_RE.sub(_replace_phone, without_email[cursor:]))
    return "".join(parts)


def redact_data(value: Any) -> Any:
    """Recursively redact strings in dicts/lists without changing keys."""

    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {key: redact_data(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_data(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_data(item) for item in value)
    return value
