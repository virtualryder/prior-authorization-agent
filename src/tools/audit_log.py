"""
Structured audit logging — same JSONL pattern as the 311 agent but plugged
into the stricter PHI redactor (HIPAA Safe Harbor) instead of the lighter PII
redactor.

Every node decision, retrieval, verifier check, and HITL action writes a row.
In production this would ship to a SIEM (CloudWatch, Splunk) backed by a
BAA-covered service.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import AUDIT_LOG_DIR
from ..utils.phi import redact_dict


def _today_log_path() -> Path:
    AUDIT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    return AUDIT_LOG_DIR / f"audit_{datetime.now(timezone.utc):%Y%m%d}.jsonl"


def emit(
    *,
    case_id: str,
    actor: str,
    event: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Append a structured audit entry. Returns the entry dict so callers can
    pipe it into the agent's `audit_trail` state field for UI display.
    """
    entry = {
        "case_id": case_id,
        "ts": datetime.now(timezone.utc).isoformat(),
        "actor": actor,
        "event": event,
        "details": redact_dict(details or {}),
    }
    with _today_log_path().open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry
