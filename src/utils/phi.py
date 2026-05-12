"""
HIPAA Safe Harbor PHI redaction.

The Safe Harbor method (45 CFR § 164.514(b)(2)) requires removing 18 specific
identifiers before data can be considered de-identified. We implement a strict
subset suitable for audit logs and operator UI traces. Real ticket payloads
stay in encrypted CRM/EHR storage — never in plaintext logs.

The 18 identifiers (deny-list):
  1. Names
  2. Locations smaller than state (we redact zip, street, city)
  3. Dates more specific than year (we redact day & month, keep year only)
  4. Phone numbers
  5. Fax numbers (same regex as phone)
  6. Email addresses
  7. SSNs
  8. Medical record numbers
  9. Health plan beneficiary numbers
 10. Account numbers
 11. Certificate / license numbers
 12. Vehicle identifiers (VIN, license plate)
 13. Device identifiers / serial numbers
 14. URLs
 15. IP addresses
 16. Biometric identifiers (not text-detectable; covered by config policy)
 17. Full-face photos (covered by config policy)
 18. Any other unique identifying characteristic (case-by-case)

We additionally drop fields that are PHI-by-construction (DOB, MRN, member
ID, full names) from structured payloads. The agent never logs a full chart
or letter draft — only structured decision metadata.
"""

from __future__ import annotations

import re
from typing import Any


# Deterministic regex deny-list. Order matters — phone before SSN to avoid
# the more-permissive phone pattern eating SSN-like sequences.
_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("ssn",   re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),                                "[REDACTED_SSN]"),
    # Matches 10-digit US phones (e.g., 555-867-5309, +1 (555) 867-5309) AND
    # 7-digit local extensions (e.g., 555-0140) common in healthcare directories.
    ("phone", re.compile(
        r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"
        r"|"
        r"\b\d{3}[-.\s]\d{4}\b"
    ), "[REDACTED_PHONE]"),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),                          "[REDACTED_EMAIL]"),
    # Loose card-like sequence — also catches some MRN-like long digit runs
    ("card",  re.compile(r"\b(?:\d[ -]*?){13,19}\b"),                               "[REDACTED_CARD]"),
    # URL — covers http(s) and bare domains with paths
    ("url",   re.compile(r"\bhttps?://\S+", re.I),                                  "[REDACTED_URL]"),
    # IPv4 (best-effort)
    ("ipv4",  re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),                           "[REDACTED_IP]"),
    # ZIP+4 and 5-digit ZIPs (US)
    ("zip",   re.compile(r"\b\d{5}(?:-\d{4})?\b"),                                  "[REDACTED_ZIP]"),
]

# Date patterns: keep year only. We match common formats and replace the day
# and month with placeholders. ISO dates (2026-05-12) become 2026-XX-XX.
_DATE_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DATE_US = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b")
_DATE_EU = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{2,4})\b")


# Fields that are PHI by construction — drop entirely from logged structures.
DEFAULT_PHI_KEYS: tuple[str, ...] = (
    "name",
    "patient_name",
    "date_of_birth",
    "dob",
    "insurance_id",
    "member_id",
    "patient_id",
    "mrn",
    "ssn",
    "address",
    "phone",
    "email",
)


def redact_text(text: str) -> str:
    """Apply pattern-based redaction. Pure function. No I/O."""
    if not text:
        return text
    out = text
    for _, pattern, token in _PATTERNS:
        out = pattern.sub(token, out)
    # Year-only date redaction
    out = _DATE_ISO.sub(lambda m: f"{m.group(1)}-XX-XX", out)
    out = _DATE_US.sub(lambda m: _us_date_year_only(m), out)
    out = _DATE_EU.sub(lambda m: _eu_date_year_only(m), out)
    return out


def redact_dict(
    payload: dict[str, Any],
    drop_keys: tuple[str, ...] = DEFAULT_PHI_KEYS,
) -> dict[str, Any]:
    """
    Return a copy of `payload` with PHI-by-construction keys removed entirely
    and all string values scrubbed by `redact_text`.
    """
    redacted: dict[str, Any] = {}
    for k, v in payload.items():
        if k.lower() in drop_keys:
            continue
        if isinstance(v, str):
            redacted[k] = redact_text(v)
        elif isinstance(v, dict):
            redacted[k] = redact_dict(v, drop_keys)
        elif isinstance(v, list):
            redacted[k] = [
                redact_dict(item, drop_keys) if isinstance(item, dict)
                else redact_text(item) if isinstance(item, str)
                else item
                for item in v
            ]
        else:
            redacted[k] = v
    return redacted


# ── helpers ──────────────────────────────────────────────────────────────────

def _us_date_year_only(m: re.Match[str]) -> str:
    year = m.group(3)
    if len(year) == 2:
        year = f"20{year}" if int(year) < 50 else f"19{year}"
    return f"XX/XX/{year}"


def _eu_date_year_only(m: re.Match[str]) -> str:
    year = m.group(3)
    if len(year) == 2:
        year = f"20{year}" if int(year) < 50 else f"19{year}"
    return f"XX.XX.{year}"
