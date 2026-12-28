from __future__ import annotations

import json
from pathlib import Path

from shadow_eval.redact import EMAIL_TOKEN, PHONE_TOKEN, redact_data, redact_text


def test_redacts_email() -> None:
    assert redact_text("contact alice@example.com now") == f"contact {EMAIL_TOKEN} now"


def test_redacts_international_and_plain_phones() -> None:
    assert redact_text("call +1 (555) 123-4567") == f"call {PHONE_TOKEN}"
    assert redact_text("call 5551234567") == f"call {PHONE_TOKEN}"
    assert redact_text("call 01712-345678") == f"call {PHONE_TOKEN}"


def test_does_not_redact_iso_dates_or_amounts() -> None:
    assert redact_text("due 2026-12-03") == "due 2026-12-03"
    assert redact_text("amount 1234.50") == "amount 1234.50"
    assert redact_text("case-000123") == "case-000123"


def test_does_not_redact_iso_datetimes() -> None:
    for value in (
        "2026-12-02T20:18:54+00:00",
        "2026-12-02T20:18:54.123456Z",
        "2026-12-02 20:18:54",
        "generated 2026-12-02T20:18:54.123456+00:00 by tool",
    ):
        assert redact_text(value) == value


def test_redacts_nested_structures() -> None:
    data = {
        "email": "a@b.co",
        "items": [{"phone": "+880 1712 345678"}, "plain"],
        "count": 3,
    }
    redacted = redact_data(data)
    assert redacted["email"] == EMAIL_TOKEN
    assert redacted["items"][0]["phone"] == PHONE_TOKEN
    assert redacted["count"] == 3
    assert redacted["items"][1] == "plain"


def test_redaction_gold_cases() -> None:
    path = Path(__file__).parent / "gold" / "redaction_cases.json"
    for case in json.loads(path.read_text(encoding="utf-8")):
        assert redact_text(case["input"]) == case["expected"], case["input"]


def test_keys_are_intentionally_unchanged() -> None:
    key = "a@example.invalid"
    phone = "202-555-0101"
    assert redact_data({key: {phone: [key, phone]}}) == {
        key: {phone: [EMAIL_TOKEN, PHONE_TOKEN]}
    }


def test_redacts_phones_with_arabic_indic_digits() -> None:
    # Arabic-Indic, extended Arabic-Indic, and mixed-script phone numbers.
    assert redact_text("call +٢٠ ١٠٠ ١٢٣ ٤٥٦٧") == f"call {PHONE_TOKEN}"
    assert redact_text("call +۹۸ ۹۱۲ ۳۴۵ ۶۷۸۹") == f"call {PHONE_TOKEN}"
    assert redact_text("call +20 ١٠٠ 123 ٤٥٦٧") == f"call {PHONE_TOKEN}"


def test_does_not_redact_iso_date_with_arabic_indic_digits() -> None:
    assert redact_text("due ٢٠٢٦-١٢-٢٥") == "due ٢٠٢٦-١٢-٢٥"


def test_redacts_phones_with_bengali_digits() -> None:
    # Bengali and mixed Bengali/Arabic-Indic phone numbers.
    assert redact_text("call +২০ ১০০ ১২৩ ৪৫৬৭") == f"call {PHONE_TOKEN}"
    assert redact_text("call +20 ১০০ 123 ৪৫৬৭") == f"call {PHONE_TOKEN}"
    assert redact_text("call +২০ ১০০ ١٢٣ ٤٥٦٧") == f"call {PHONE_TOKEN}"


def test_does_not_redact_iso_date_with_bengali_digits() -> None:
    assert redact_text("due ২০২৬-১২-২৫") == "due ২০২৬-১২-২৫"

