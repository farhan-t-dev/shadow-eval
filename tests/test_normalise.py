from __future__ import annotations

from decimal import Decimal

import pytest

from shadow_eval.config import FieldRule, NormalizerConfig
from shadow_eval.models import Action, Source
from shadow_eval.normalise import (
    convert_digits,
    date_distance_days,
    normalise_action,
    normalise_case_id,
    normalise_currency,
    normalise_date,
    normalise_identifier,
    normalise_number,
    normalise_phone,
    normalise_scalar,
    parse_amount,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("০১২৩৪৫৬৭৮৯", "0123456789"),
        ("٠١٢٣٤٥٦٧٨٩", "0123456789"),
        ("۰۱۲۳۴۵۶۷۸۹", "0123456789"),
        ("Ticket ১২৩", "Ticket 123"),
        ("١٢٣٫٤٥", "123.45"),
    ],
)
def test_convert_digits(raw: str, expected: str) -> None:
    assert convert_digits(raw) == expected


def test_convert_digits_mixed_arabic_and_extended() -> None:
    # Arabic-Indic (U+0660..) and extended Arabic-Indic (U+06F0..) in one string.
    assert convert_digits("١٢٣۴۵۶") == "123456"


def test_normalise_currency_arabic_indic_digits() -> None:
    # Arabic thousands separator (U+066C) and decimal separator (U+066B).
    assert normalise_currency("١٬٢٣٤٫٥٠") == "1234.50"
    assert normalise_currency("۱۲۳۴٫۵") == "1234.50"


def test_normalise_phone_arabic_indic_digits() -> None:
    assert normalise_phone("+٢٠ ١٠٠ ١٢٣ ٤٥٦٧") == "201001234567"
    assert normalise_phone("+20 ١٠٠ 123 ٤٥٦٧") == "201001234567"


def test_normalise_date_arabic_indic_digits() -> None:
    assert normalise_date("٢٥/١٢/٢٠٢٦") == "2026-12-25"
    assert normalise_date("۲۰۲۶-۱۲-۲۵") == "2026-12-25"


def test_normalise_number_and_identifier_arabic_indic_digits() -> None:
    assert normalise_number("٤٢") == Decimal("42")
    assert normalise_number("۴۲٫۵") == Decimal("42.5")
    assert normalise_identifier("CASE-١٢٣") == "case-123"


def test_convert_digits_mixed_bengali_and_arabic_indic() -> None:
    # Bengali (U+09E6..) and Arabic-Indic (U+0660..) in one string.
    assert convert_digits("১২৩٤٥٦") == "123456"
    assert convert_digits("Order 123") == "Order 123"


def test_normalise_currency_bengali_digits() -> None:
    assert normalise_currency("১,২৩৪.৫০") == "1234.50"


def test_normalise_phone_bengali_digits() -> None:
    assert normalise_phone("+২০ ১০০ ১২৩ ৪৫৬৭") == "201001234567"
    assert normalise_phone("+20 ১০০ 123 ৪৫৬৭") == "201001234567"


def test_normalise_date_bengali_digits() -> None:
    assert normalise_date("২৫/১২/২০২৬") == "2026-12-25"
    assert normalise_date("২০২৬-১২-২৫") == "2026-12-25"


def test_normalise_number_and_identifier_bengali_digits() -> None:
    assert normalise_number("৪২") == Decimal("42")
    assert normalise_number("৪২.৫") == Decimal("42.5")
    assert normalise_identifier("CASE-১২৩") == "case-123"


def test_identifier_trims_and_lowercases() -> None:
    assert normalise_identifier("  ReFund  ") == "refund"
    assert normalise_identifier("Order  123") == "order 123"


def test_currency_canonicalises_symbols_commas_and_bangla_digits() -> None:
    assert normalise_currency("$1,234.5") == "1234.50"
    assert normalise_currency("৳৫০০") == "500.00"
    assert normalise_currency("EUR 12") == "12.00"
    assert normalise_currency("unknown") == "unknown"


def test_parse_amount_rejects_non_finite_and_empty() -> None:
    assert parse_amount("NaN") is None
    assert parse_amount("inf") is None
    assert parse_amount("") is None
    assert parse_amount("   ") is None


def test_parse_amount_uses_the_last_separator_as_decimal() -> None:
    assert parse_amount("1.200,50") == Decimal("1200.50")
    assert parse_amount("1,200.50") == Decimal("1200.50")


def test_parse_amount_lone_comma_with_three_digits_is_ambiguous() -> None:
    assert parse_amount("1,500") is None
    assert parse_amount("1,500", decimal_separator=".") == Decimal("1500")
    assert parse_amount("1,500", decimal_separator=",") == Decimal("1.500")


def test_parse_amount_handles_bangla_currency_digits() -> None:
    assert parse_amount("৳১,২০০") is None
    assert parse_amount("৳১,২০০", decimal_separator=".") == Decimal("1200")


def test_currency_does_not_extract_a_number_from_arbitrary_text() -> None:
    assert normalise_currency("500 USD and 100 BDT") == "500 USD and 100 BDT"
    assert normalise_currency("1.200,50") == "1200.50"
    assert normalise_currency("1,500") == "1,500"


def test_currency_decimal_separator_is_configurable() -> None:
    rule = FieldRule(normalizer="currency", decimal_separator=".")
    assert normalise_scalar("1,500", rule) == "1500.00"


def test_phone_keeps_digits_only() -> None:
    assert normalise_phone("+1 (555) 123-4567") == "15551234567"
    assert normalise_phone("০১৭১২-৩৪৫৬৭৮") == "01712345678"


def test_date_normalises_common_formats() -> None:
    assert normalise_date("2026/12/03") == "2026-12-03"
    assert normalise_date("03-12-2026") == "2026-12-03"
    assert normalise_date("2026-12-03T10:30:00Z") == "2026-12-03T10:30:00+00:00"
    assert normalise_date("3 December 2026") == "3 december 2026"


def test_date_distance() -> None:
    assert date_distance_days("2026-12-01", "2026-12-03") == 2.0
    assert date_distance_days("2026-12-01T10:00:00", "2026-12-03T09:00:00") == 2.0
    assert date_distance_days("not-a-date", "2026-12-03") is None


def test_number_normaliser() -> None:
    rule = FieldRule(normalizer="number")
    assert normalise_scalar("42", rule) == 42
    assert normalise_scalar("4.5", rule) == 4.5
    assert normalise_scalar("n/a", rule) == "n/a"


def test_number_normaliser_preserves_18_digit_integer() -> None:
    assert normalise_number("123456789012345678") == 123456789012345678


def test_normalise_action_uses_per_field_rules() -> None:
    config = NormalizerConfig(
        fields={
            "amount": FieldRule(normalizer="currency"),
            "text": FieldRule(normalizer="text", free_text=True),
            "phone": FieldRule(normalizer="phone"),
        }
    )
    action = Action(
        case_id="CASE-1",
        source=Source.AGENT,
        action_type=" REFUND ",
        target=" Order-9 ",
        fields={
            "amount": "৳১,২০০.৫",
            "text": "  Thanks   for waiting ",
            "phone": "+880 1712-345678",
            "note": "  hello  ",
        },
        timestamp="2026/12/03",
    )
    normalised = normalise_action(action, config)
    assert normalised.action_type == "refund"
    assert normalised.target == "order-9"
    assert normalised.fields == {
        "amount": "1200.50",
        "text": "Thanks for waiting",
        "phone": "8801712345678",
        "note": "hello",
    }
    assert normalised.timestamp == "2026-12-03"
    assert normalised.raw == action.raw


def test_case_id_is_stripped_nfc_and_digit_converted() -> None:
    action = Action(
        case_id=" Cafe\u0301 ١٢٣ ",
        source=Source.AGENT,
        action_type="refund",
        target="order-1",
    )
    assert normalise_action(action, NormalizerConfig()).case_id == "Café 123"


def test_case_id_int_is_coerced_to_text() -> None:
    action = Action(
        case_id=123,
        source=Source.AGENT,
        action_type="refund",
        target="order-1",
    )
    assert normalise_action(action, NormalizerConfig()).case_id == "123"


def test_case_id_text_keeps_case_and_identifier_lowercases() -> None:
    action = Action(
        case_id="Case-001",
        source=Source.AGENT,
        action_type="refund",
        target="order-1",
    )
    assert normalise_action(action, NormalizerConfig()).case_id == "Case-001"
    config = NormalizerConfig(case_id=FieldRule(normalizer="identifier"))
    assert normalise_action(action, config).case_id == "case-001"


def test_case_id_strip_leading_zeros_is_opt_in() -> None:
    assert normalise_case_id("007", NormalizerConfig()) == "007"
    config = NormalizerConfig(case_id_strip_leading_zeros=True)
    assert normalise_case_id("007", config) == "7"
    assert normalise_case_id("000", config) == "0"
    assert normalise_case_id("r007", config) == "r007"


def test_normalise_action_strips_and_lowercases_field_names() -> None:
    config = NormalizerConfig(fields={"amount": FieldRule(normalizer="currency")})
    action = Action(
        case_id="c1",
        source=Source.AGENT,
        action_type="refund",
        target="order-1",
        fields={" Amount ": "10.00"},
    )
    normalised = normalise_action(action, config)
    assert normalised.fields == {"amount": "10.00"}


def test_unknown_normalizer_is_rejected() -> None:
    with pytest.raises(ValueError):
        FieldRule(normalizer="does-not-exist")
