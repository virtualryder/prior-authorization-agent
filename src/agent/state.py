"""
LangGraph state for the Prior Authorization agent.

Key differences from the 311 agent's state:
  - Uses Pydantic models from `src.models` rather than ad-hoc TypedDict
    sub-schemas, so structured-output validation flows naturally.
  - Has dedicated fields for map-reduce: `pending_criteria` (the planner's
    output) and `evaluations` (the executors' accumulated results via
    `operator.add` so parallel writers don't clobber each other).
  - Has a `verifier_cycle` counter to bound the citation-verifier loop.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, Optional, TypedDict

from ..models.chart import PatientChart
from ..models.pa_letter import (
    CriterionEvaluation,
    EvidenceMap,
    PALetter,
    TherapyRequest,
)
from ..models.policy import Criterion, Policy


# ── Sub-schemas not in models/ (graph-control only) ─────────────────────────

class HumanReview(TypedDict, total=False):
    required: bool
    reason: str                # 'criterion_not_met' | 'low_confidence' | 'verifier_failed'
    decision: Optional[Literal["approved", "edit", "rejected"]]
    reviewer_notes: Optional[str]


class VerifierResult(TypedDict, total=False):
    passed: bool
    unsupported_citations: list[dict]   # [{criterion_id, entry_id, reason}, ...]
    cycle: int


class AuditEntry(TypedDict, total=False):
    case_id: str
    ts: str
    actor: str
    event: str
    details: dict[str, Any]


# ── Main state ──────────────────────────────────────────────────────────────

class AgentState(TypedDict, total=False):
    """Central state for the Prior Authorization graph."""

    # ── Identity ─────────────────────────────────────────────────────────────
    case_id: str

    # ── Input ────────────────────────────────────────────────────────────────
    request: TherapyRequest

    # ── Policy resolution ────────────────────────────────────────────────────
    policy: Policy

    # ── Plan: criteria the executors will evaluate ───────────────────────────
    pending_criteria: list[Criterion]

    # ── Map-reduce: parallel evaluators write into this list ────────────────
    evaluations: Annotated[list[CriterionEvaluation], operator.add]

    # ── Patient chart (loaded once at the start) ────────────────────────────
    chart: PatientChart

    # ── Reduce: evidence map built from `evaluations` ───────────────────────
    evidence_map: EvidenceMap

    # ── Decision gate output ────────────────────────────────────────────────
    decision_route: Literal["draft", "review_first", "deny_first"]

    # ── Letter pipeline ─────────────────────────────────────────────────────
    letter_draft: PALetter
    verifier: VerifierResult
    verifier_cycle: int                    # bounded by MAX_VERIFIER_CYCLES
    letter_docx: bytes                     # final rendered .docx

    # ── HITL ────────────────────────────────────────────────────────────────
    review: HumanReview

    # ── Output to user ──────────────────────────────────────────────────────
    final_message: str                     # short summary surfaced in UI

    # ── Graph control & observability ───────────────────────────────────────
    current_node: str
    errors: Annotated[list[str], operator.add]
    audit_trail: Annotated[list[AuditEntry], operator.add]
    messages: Annotated[list[Any], operator.add]
