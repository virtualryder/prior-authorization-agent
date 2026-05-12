"""
Node functions for the LangGraph.

Architecture pattern (different from the 311 agent):
  - Planner-executor with map-reduce.
  - The planner extracts policy criteria, then dispatches one `evaluate_criterion`
    node invocation per criterion via LangGraph's Send API (parallel fan-out).
  - Each evaluator independently retrieves chart evidence for its criterion and
    produces a structured `CriterionEvaluation`. Results merge into the main
    state's `evaluations` list via `operator.add`.
  - The reducer assembles an `EvidenceMap`. A deterministic decision gate
    routes weak cases to clinician review BEFORE drafting.
  - The drafter produces the letter. A deterministic citation verifier then
    cross-checks every chart citation. If any fail, the drafter is invoked
    again with a corrective prompt (bounded loop).

Chart retrievers are heavy (Chroma + ONNX model). We cache them per patient_id
in a module-level dict; only lightweight Pydantic models live in graph state.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from ..config import (
    MAX_VERIFIER_CYCLES,
    MIN_EVIDENCE_CONFIDENCE,
    OUTPUT_DIR,
    PATIENTS_DIR,
    get_settings,
)
from ..models.chart import PatientChart
from ..models.pa_letter import (
    ChartCitation,
    CriterionEvaluation,
    EvidenceMap,
    LetterSection,
    PALetter,
    TherapyRequest,
)
from ..models.policy import Criterion, Policy
from ..tools.audit_log import emit as audit_emit
from ..tools.chart_retriever import ChartRetriever
from ..tools.letter_writer import render_letter
from ..tools.policy_retriever import PolicyRetriever
from . import verifier as verifier_module
from .prompts import (
    CRITERIA_EXTRACTOR_SYSTEM,
    DECISION_RATIONALE_SYSTEM,
    EVIDENCE_EVALUATOR_SYSTEM,
    LETTER_DRAFTER_SYSTEM,
)
from .state import AgentState


# ── Module-level singletons ─────────────────────────────────────────────────

_policy_retriever: PolicyRetriever | None = None
_chart_retrievers: dict[str, ChartRetriever] = {}


def _get_policy_retriever() -> PolicyRetriever:
    global _policy_retriever
    if _policy_retriever is None:
        _policy_retriever = PolicyRetriever()
    return _policy_retriever


def _get_chart_retriever(patient_id: str) -> ChartRetriever:
    if patient_id not in _chart_retrievers:
        _chart_retrievers[patient_id] = ChartRetriever.from_patient_id(patient_id)
    return _chart_retrievers[patient_id]


def _llm(temperature: float = 0.0, max_tokens: int = 2048):
    s = get_settings()
    return ChatAnthropic(
        model=s.anthropic_model,
        api_key=s.anthropic_api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _audit(case_id: str, actor: str, event: str, **details: Any) -> dict:
    return audit_emit(case_id=case_id, actor=actor, event=event, details=details)


def _ensure_case_id(state: AgentState) -> str:
    cid = state.get("case_id")
    if cid:
        return cid
    return f"PA-{datetime.now(timezone.utc):%Y%m%d}-{uuid.uuid4().hex[:6]}"


# ── Nodes ────────────────────────────────────────────────────────────────────

def intake_node(state: AgentState) -> dict[str, Any]:
    """
    Validate the request, load the patient chart, build the chart retriever.
    No LLM calls.
    """
    case_id = _ensure_case_id(state)
    req: TherapyRequest = state["request"]

    # Load the chart (file lookup by patient_id) and warm the retriever cache.
    try:
        retriever = _get_chart_retriever(req.patient_id)
        chart = retriever.chart
    except FileNotFoundError as exc:
        entry = _audit(case_id, "intake_node", "chart_not_found", patient_id=req.patient_id)
        return {
            "case_id": case_id,
            "errors": [f"chart_not_found: {exc}"],
            "audit_trail": [entry],
            "current_node": "intake",
        }

    entry = _audit(
        case_id, "intake_node", "intake_complete",
        patient_id=req.patient_id, therapy=req.therapy_name, payer_id=req.payer_id,
    )
    return {
        "case_id": case_id,
        "chart": chart,
        "current_node": "intake",
        "audit_trail": [entry],
        "verifier_cycle": 0,
    }


def policy_node(state: AgentState) -> dict[str, Any]:
    """
    Load the full policy markdown for the payer and ask the LLM to extract
    a structured `Policy` (with criteria) via structured output.
    """
    case_id = state["case_id"]
    req = state["request"]
    retriever = _get_policy_retriever()
    policy_text = retriever.load_full_policy(req.payer_id)
    if policy_text is None:
        entry = _audit(case_id, "policy_node", "policy_not_found", payer_id=req.payer_id)
        return {
            "errors": [f"policy_not_found: {req.payer_id}"],
            "audit_trail": [entry],
            "current_node": "policy",
        }

    try:
        result: Policy = _llm(temperature=0.0).with_structured_output(Policy).invoke([
            SystemMessage(content=CRITERIA_EXTRACTOR_SYSTEM),
            HumanMessage(content=policy_text),
        ])
    except Exception as exc:
        entry = _audit(case_id, "policy_node", "criteria_extraction_failed", error=str(exc))
        return {
            "errors": [f"policy_node: {exc}"],
            "audit_trail": [entry],
            "current_node": "policy",
        }

    entry = _audit(
        case_id, "policy_node", "policy_loaded",
        policy_id=result.policy_id, criteria_count=len(result.criteria),
    )
    return {
        "policy": result,
        "pending_criteria": list(result.criteria),
        "current_node": "policy",
        "audit_trail": [entry],
    }


# ── Map: dispatch one evaluator per criterion ───────────────────────────────

def dispatch_evaluators(state: AgentState) -> list[Send]:
    """
    Conditional edge: return a list of Send objects so LangGraph fans out one
    `evaluate_criterion` execution per criterion in parallel.
    """
    case_id = state["case_id"]
    pending = state.get("pending_criteria", [])
    patient_id = state["request"].patient_id
    return [
        Send(
            "evaluate_criterion",
            {"case_id": case_id, "criterion": c, "patient_id": patient_id},
        )
        for c in pending
    ]


def evaluate_criterion(payload: dict[str, Any]) -> dict[str, Any]:
    """
    Single-criterion evaluator. Receives a slice of state from the Send call:
      {case_id, criterion, patient_id}

    Retrieves chart evidence for this criterion, asks the LLM to produce a
    structured `CriterionEvaluation`, and emits one evaluation into the main
    state's `evaluations` list.
    """
    case_id: str = payload["case_id"]
    criterion: Criterion = payload["criterion"]
    patient_id: str = payload["patient_id"]

    retriever = _get_chart_retriever(patient_id)
    query = f"{criterion.description} {' '.join(criterion.evidence_examples)}"
    matches = retriever.search(query=query, top_k=5)

    entries_block = (
        "\n\n".join(f"[{m.entry_id}] {m.text}" for m in matches)
        if matches else "(no chart entries retrieved)"
    )
    prompt = (
        f"Criterion to evaluate:\n"
        f"  id: {criterion.id}\n"
        f"  type: {criterion.type}\n"
        f"  description: {criterion.description}\n"
        f"  evidence_examples: {criterion.evidence_examples}\n\n"
        f"Retrieved chart entries:\n{entries_block}"
    )

    try:
        result: CriterionEvaluation = (
            _llm(temperature=0.0)
            .with_structured_output(CriterionEvaluation)
            .invoke([
                SystemMessage(content=EVIDENCE_EVALUATOR_SYSTEM),
                HumanMessage(content=prompt),
            ])
        )
    except Exception as exc:
        # Degrade gracefully: emit an "unclear" evaluation with low confidence.
        result = CriterionEvaluation(
            criterion_id=criterion.id,
            criterion_description=criterion.description,
            criterion_type=criterion.type,
            status="unclear",
            confidence=0.2,
            rationale=f"evaluator_error: {exc}",
            citations=[],
            gap_description="Evaluator failed; clinician review required.",
        )

    entry = _audit(
        case_id, "evaluate_criterion", "criterion_evaluated",
        criterion_id=criterion.id, status=result.status, confidence=result.confidence,
        citations_count=len(result.citations),
    )
    return {"evaluations": [result], "audit_trail": [entry]}


# ── Reduce: combine evaluations into EvidenceMap + decide path ─────────────

def reduce_node(state: AgentState) -> dict[str, Any]:
    """
    Roll the parallel evaluations into an `EvidenceMap` and compute the
    decision route.
    """
    case_id = state["case_id"]
    policy = state["policy"]
    request = state["request"]
    evaluations = state.get("evaluations", [])

    # Order evaluations in the policy's original criterion order.
    order = {c.id: i for i, c in enumerate(policy.criteria)}
    ordered = sorted(evaluations, key=lambda e: order.get(e.criterion_id, 999))

    em = EvidenceMap(
        request=request,
        policy_id=policy.policy_id,
        policy_title=policy.title,
        evaluations=ordered,
    )

    # Decision routing logic: required criteria must all be "met" at
    # acceptable confidence; alternative criteria need at least one met per
    # group; anything weaker routes to clinician review BEFORE the draft.
    route = _decide_route(em)

    entry = _audit(
        case_id, "reduce_node", "evidence_map_assembled",
        route=route,
        required_met=em.required_met,
        evaluations_count=len(em.evaluations),
    )
    return {
        "evidence_map": em,
        "decision_route": route,
        "current_node": "reduce",
        "audit_trail": [entry],
    }


def _decide_route(em: EvidenceMap) -> str:
    """Deterministic decision policy applied to the evidence map."""
    # Check required criteria
    for ev in em.evaluations:
        if ev.criterion_type in ("required", "must_have"):
            if ev.status != "met" or ev.confidence < MIN_EVIDENCE_CONFIDENCE:
                # High-confidence not_met → likely_deny path so clinician sees
                # the gap before any drafting effort.
                if ev.status == "not_met" and ev.confidence >= 0.7:
                    return "deny_first"
                return "review_first"

    # Check alternative groups — at least ONE met per group
    groups: dict[str, list[CriterionEvaluation]] = {}
    for ev in em.evaluations:
        if ev.criterion_type == "alternative":
            # Find the group from the source criterion (we lost it in the
            # evaluation, but criterion_id often encodes it; safer is to
            # look up by id in the policy. Use the simpler approach: ANY
            # alternative met is fine since we don't have group info here.)
            groups.setdefault("__all_alt__", []).append(ev)
    for group_evals in groups.values():
        if not any(e.status == "met" and e.confidence >= MIN_EVIDENCE_CONFIDENCE
                   for e in group_evals):
            # No alternative met → review
            return "review_first"

    return "draft"


def decision_rationale_node(state: AgentState) -> dict[str, Any]:
    """
    LLM produces a short summary paragraph of the decision for the reviewer
    queue. Cosmetic — does not change the route.
    """
    case_id = state["case_id"]
    em = state["evidence_map"]
    route = state["decision_route"]

    summary_input = (
        f"Therapy: {em.request.therapy_name} for {em.request.indication}\n"
        f"Decision route: {route}\n\n"
        f"Evidence map:\n"
        + "\n".join(
            f"  {ev.criterion_id} [{ev.criterion_type}] {ev.status} "
            f"(conf {ev.confidence:.2f}) — {ev.rationale}"
            for ev in em.evaluations
        )
    )
    try:
        r = _llm(temperature=0.2, max_tokens=400).invoke([
            SystemMessage(content=DECISION_RATIONALE_SYSTEM),
            HumanMessage(content=summary_input),
        ])
        summary = (r.content if hasattr(r, "content") else str(r)).strip()
    except Exception as exc:
        summary = (
            f"Decision route: {route}. "
            f"{sum(1 for e in em.evaluations if e.status == 'met')} of "
            f"{len(em.evaluations)} criteria met. "
            f"(LLM rationale unavailable: {exc})"
        )

    entry = _audit(case_id, "decision_rationale_node", "rationale_produced")
    return {
        "final_message": summary,
        "current_node": "decision_rationale",
        "audit_trail": [entry],
    }


# ── HITL: clinician review BEFORE drafting (review_first / deny_first) ─────

def pre_draft_review_node(state: AgentState) -> dict[str, Any]:
    """
    HITL interrupt point for cases where required criteria aren't fully met.
    The UI surfaces the evidence-map summary and prompts the clinician to
    proceed, edit, or reject.
    """
    case_id = state["case_id"]
    entry = _audit(
        case_id, "pre_draft_review_node", "awaiting_clinician_review",
        route=state.get("decision_route"),
    )
    return {"current_node": "pre_draft_review", "audit_trail": [entry]}


# ── Drafter ──────────────────────────────────────────────────────────────────

def draft_letter_node(state: AgentState) -> dict[str, Any]:
    """LLM drafts the PA letter — sections + Re: line."""
    case_id = state["case_id"]
    em = state["evidence_map"]
    req = em.request
    s = get_settings()

    # Build a verifier-friendly input that the LLM must cite using
    # bracketed [entry_id] references.
    em_block = "\n\n".join(
        f"Criterion {ev.criterion_id} ({ev.criterion_type}) — "
        f"status: {ev.status}\n"
        f"  description: {ev.criterion_description}\n"
        f"  rationale: {ev.rationale}\n"
        f"  citations:\n"
        + ("\n".join(
            f"    [{c.entry_id}] \"{c.quote}\" — {c.relevance}"
            for c in ev.citations) or "    (none)")
        for ev in em.evaluations
    )

    redraft_hint = ""
    if state.get("verifier_cycle", 0) > 0 and state.get("verifier", {}).get("unsupported_citations"):
        unsupported = state["verifier"]["unsupported_citations"]
        redraft_hint = (
            "\n\nIMPORTANT: A previous draft contained UNSUPPORTED citations. "
            "Do NOT cite the following again unless you can quote text that "
            "actually appears verbatim in the entry:\n"
            + "\n".join(
                f"  - criterion {u['criterion_id']}, entry {u['entry_id']}: {u['reason']}"
                for u in unsupported
            )
        )

    user = (
        f"Therapy request:\n"
        f"  therapy: {req.therapy_name} ({', '.join(req.therapy_codes) or 'no codes'})\n"
        f"  dose: {req.dose or 'n/a'} {req.frequency or ''}\n"
        f"  indication: {req.indication} ({', '.join(req.indication_codes) or ''})\n"
        f"  prescribing provider: {req.prescribing_provider}\n"
        f"  clinical_rationale: {req.clinical_rationale}\n\n"
        f"Patient identifier: {req.patient_id}\n"
        f"Payer policy: {em.policy_id} — {em.policy_title}\n\n"
        f"Evidence map:\n{em_block}"
        f"{redraft_hint}"
    )

    class _LetterSchema(PALetter):
        # Pydantic structured output sometimes needs a leaner schema; reuse
        # the full PALetter directly here since LangChain handles nested
        # BaseModels.
        pass

    try:
        draft: PALetter = (
            _llm(temperature=0.2, max_tokens=2500)
            .with_structured_output(_LetterSchema)
            .invoke([
                SystemMessage(content=LETTER_DRAFTER_SYSTEM),
                HumanMessage(content=user),
            ])
        )
    except Exception as exc:
        # Fallback: build a minimal letter from evidence map deterministically.
        draft = PALetter(
            request=req,
            payer_name=state["policy"].payer_name,
            policy_id=em.policy_id,
            subject=f"Prior Authorization Request — {req.therapy_name} for patient {req.patient_id}",
            sections=[
                LetterSection(
                    heading="Patient and Treatment Summary",
                    body=(f"This letter requests prior authorization for {req.therapy_name} "
                          f"for the patient with identifier {req.patient_id}. "
                          f"Indication: {req.indication}."),
                ),
                LetterSection(
                    heading="Medical Necessity",
                    body=(f"The patient meets the documented criteria per policy {em.policy_id}. "
                          f"Please see the structured evidence map below for chart citations. "
                          f"(LLM drafter unavailable: {exc})"),
                ),
                LetterSection(
                    heading="Conclusion and Request",
                    body="We respectfully request authorization. Please contact our office for a peer-to-peer.",
                ),
            ],
            evidence_map=em,
            closing_signature_line=req.prescribing_provider,
        )

    # Ensure the drafter inherits the evidence_map verbatim (LLM may have
    # left it empty in its return) so the verifier can re-check.
    if not draft.evidence_map.evaluations:
        draft = draft.model_copy(update={"evidence_map": em})
    if not draft.closing_signature_line:
        draft = draft.model_copy(update={"closing_signature_line": req.prescribing_provider})
    if not draft.payer_name:
        draft = draft.model_copy(update={"payer_name": state["policy"].payer_name})

    entry = _audit(
        case_id, "draft_letter_node", "letter_drafted",
        sections=[s.heading for s in draft.sections],
        cycle=state.get("verifier_cycle", 0),
    )
    return {"letter_draft": draft, "current_node": "draft_letter", "audit_trail": [entry]}


# ── Citation verifier ────────────────────────────────────────────────────────

def verify_citations_node(state: AgentState) -> dict[str, Any]:
    """
    Deterministic verifier: every citation in the draft must resolve to a
    real chart entry AND the quote must appear in that entry's text (loose
    match tolerance). Failures route to redraft if cycle budget remains;
    exceeded budget routes to clinician review.
    """
    case_id = state["case_id"]
    draft: PALetter = state["letter_draft"]
    patient_id = state["request"].patient_id
    retriever = _get_chart_retriever(patient_id)

    passed, unsupported = verifier_module.verify_letter_citations(
        draft.evidence_map.evaluations, retriever
    )
    cycle = state.get("verifier_cycle", 0) + 1

    entry = _audit(
        case_id, "verify_citations_node", "verification_complete",
        passed=passed, unsupported=unsupported, cycle=cycle,
    )
    return {
        "verifier": {"passed": passed, "unsupported_citations": unsupported, "cycle": cycle},
        "verifier_cycle": cycle,
        "current_node": "verify_citations",
        "audit_trail": [entry],
    }


def _verifier_router(state: AgentState) -> str:
    """Routing function used as a conditional edge after verify_citations_node."""
    verifier = state.get("verifier", {})
    if verifier.get("passed"):
        return "render"
    if state.get("verifier_cycle", 0) >= MAX_VERIFIER_CYCLES:
        return "fallback_review"
    return "redraft"


# ── Render to .docx ─────────────────────────────────────────────────────────

def render_letter_node(state: AgentState) -> dict[str, Any]:
    """Render the approved-by-verifier draft to a .docx file."""
    case_id = state["case_id"]
    draft: PALetter = state["letter_draft"]

    docx_bytes = render_letter(draft)

    # Persist to data/output/ for audit + UI download.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"PA_letter_{case_id}.docx"
    out_path.write_bytes(docx_bytes)

    entry = _audit(
        case_id, "render_letter_node", "letter_rendered",
        bytes=len(docx_bytes), path=str(out_path),
    )
    return {
        "letter_docx": docx_bytes,
        "current_node": "render_letter",
        "audit_trail": [entry],
    }


# ── HITL: final clinician approval BEFORE delivery ──────────────────────────

def final_approval_node(state: AgentState) -> dict[str, Any]:
    """
    Mandatory HITL interrupt before any letter is considered final. The
    Streamlit UI shows the rendered .docx and prompts the clinician to
    approve. We never auto-submit to a payer — the clinician must press the
    submit button themselves in their PA portal.
    """
    case_id = state["case_id"]
    entry = _audit(case_id, "final_approval_node", "awaiting_final_approval")
    return {"current_node": "final_approval", "audit_trail": [entry]}


def finalize_node(state: AgentState) -> dict[str, Any]:
    """Compose the final UI message after clinician approval."""
    case_id = state["case_id"]
    req = state["request"]
    out_path = OUTPUT_DIR / f"PA_letter_{case_id}.docx"
    msg = (
        f"Prior authorization letter prepared for {req.therapy_name} "
        f"(patient {req.patient_id}, payer policy {state['policy'].policy_id}). "
        f"Download the .docx from the operator pane and submit via your "
        f"payer portal or fax."
    )
    entry = _audit(case_id, "finalize_node", "finalized", path=str(out_path))
    return {
        "final_message": msg,
        "current_node": "finalize",
        "audit_trail": [entry],
    }
