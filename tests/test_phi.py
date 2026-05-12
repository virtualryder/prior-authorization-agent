"""
HIPAA Safe Harbor PHI redaction tests.

Deterministic — no API key required. These tests lock in the patterns so a
regression cannot silently let PHI leak through to audit logs.
"""

from __future__ import annotations

import pytest

from src.utils.phi import redact_dict, redact_text


@pytest.mark.parametrize("raw,must_contain,must_not_contain", [
    ("SSN 123-45-6789",           "[REDACTED_SSN]",   "123-45-6789"),
    ("Call 555-867-5309 today",   "[REDACTED_PHONE]", "555-867-5309"),
    ("Email jane@example.com",    "[REDACTED_EMAIL]", "jane@example.com"),
    ("Visit https://hospital.example.com/charts", "[REDACTED_URL]", "hospital.example.com"),
    ("Server IP 10.0.4.22",       "[REDACTED_IP]",    "10.0.4.22"),
    ("Lives in zip 60614 area",   "[REDACTED_ZIP]",   "60614"),
])
def test_pattern_redactions(raw, must_contain, must_not_contain):
    out = redact_text(raw)
    assert must_contain in out
    assert must_not_contain not in out


@pytest.mark.parametrize("raw,expected_pattern", [
    ("Seen on 2026-04-15 for follow-up",       "2026-XX-XX"),
    ("Admitted 04/15/2026",                     "XX/XX/2026"),
    ("Surgery 15.04.2026",                      "XX.XX.2026"),
])
def test_dates_collapse_to_year_only(raw, expected_pattern):
    out = redact_text(raw)
    assert expected_pattern in out


def test_redact_dict_drops_phi_keys():
    payload = {
        "patient_id": "MRN-100001",
        "name": "Jordan Reyes",
        "date_of_birth": "1962-04-18",
        "insurance_id": "HHP-77781",
        "diagnosis": "metastatic colorectal cancer",
        "note": "Patient seen on 2026-05-01 by Dr. Singh at 555-0140",
    }
    out = redact_dict(payload)
    # PHI-by-construction keys are dropped entirely
    for forbidden in ("patient_id", "name", "date_of_birth", "insurance_id"):
        assert forbidden not in out
    # Non-PHI keys survive
    assert "diagnosis" in out
    # Free-text values are scrubbed for residual PHI patterns
    assert "[REDACTED_PHONE]" in out["note"]
    assert "2026-XX-XX" in out["note"]


def test_redact_dict_recurses_nested_structures():
    out = redact_dict({
        "case": {
            "patient_id": "MRN-9",          # dropped at this depth too
            "contact": "555-0100",
            "siblings": [
                {"name": "X", "phone": "555-0001"},   # name dropped, phone redacted
            ],
        }
    })
    assert "patient_id" not in out["case"]
    assert "[REDACTED_PHONE]" in out["case"]["contact"]
    assert "name" not in out["case"]["siblings"][0]
    assert "[REDACTED_PHONE]" in out["case"]["siblings"][0]["phone"]


def test_empty_text_handled_gracefully():
    assert redact_text("") == ""
    assert redact_text(None) is None        # type: ignore[arg-type]


def test_redact_text_passes_clean_clinical_prose():
    # Without identifiable patterns it should be a no-op aside from any date
    # collapsing (this string has none).
    s = "Patient meets ECOG 1 with KRAS G12D mutation on tumor NGS panel."
    assert redact_text(s) == s
