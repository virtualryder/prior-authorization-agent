# Architecture

This document expands on the architectural choices summarized in the README and is intended for engineers evaluating the project for adaptation, audit, or extension.

## Design Goals

1. **The agent never auto-submits.** The deliverable is a downloadable .docx for the clinician to submit themselves. This is non-negotiable in a regulated domain.
2. **Fabricated citations are structurally hard.** Every chart citation in the letter must resolve back to a real chart entry AND quote text that appears in that entry. A deterministic verifier enforces this; a prompt regression cannot bypass it.
3. **Policy decisions are deterministic.** The route between "draft immediately" and "clinician review first" is a few lines of Python over the structured evidence map, not an LLM judgment call.
4. **PHI is reduced to its minimum-necessary form everywhere it crosses a trust boundary.** Logs, UI traces, and LLM prompts all run through HIPAA Safe Harbor redaction.
5. **The mocked services have realistic interfaces.** Each tool client (PolicyRetriever, ChartRetriever, LetterWriter) is a clean Python class with a method signature that maps cleanly onto the real systems it stands in for.

## Layered View

```
┌──────────────────────────────────────────────────────────────────┐
│  Presentation                                                    │
│  ─ Streamlit (clinician request + reasoning trace + HITL panels) │
├──────────────────────────────────────────────────────────────────┤
│  Orchestration                                                   │
│  ─ LangGraph: typed state, parallel Send fan-out, conditional    │
│    edges, cyclical verifier, two HITL interrupts                 │
├──────────────────────────────────────────────────────────────────┤
│  Reasoning                                                       │
│  ─ Criteria extractor (LLM, Pydantic Policy)                     │
│  ─ Evidence evaluator × N parallel (LLM, Pydantic Evaluation)    │
│  ─ Decision rationale writer (LLM, free text)                    │
│  ─ Letter drafter (LLM, Pydantic PALetter)                       │
├──────────────────────────────────────────────────────────────────┤
│  Policy & Verification (deterministic)                           │
│  ─ Decision gate (`_decide_route`)                               │
│  ─ Citation verifier (substring + 80%-word tolerance)            │
│  ─ HIPAA Safe Harbor redactor                                    │
├──────────────────────────────────────────────────────────────────┤
│  Integration façades                                             │
│  ─ PolicyRetriever (Chroma → payer policy library)               │
│  ─ ChartRetriever (Chroma → EHR FHIR API)                        │
│  ─ LetterWriter (python-docx → payer portal / fax)               │
│  ─ AuditLog (JSONL → SIEM / CloudWatch / Splunk)                 │
└──────────────────────────────────────────────────────────────────┘
```

## Map-Reduce Pattern

The defining architectural choice is the use of LangGraph's `Send` API for parallel evaluation of criteria:

1. The policy node extracts a structured `Policy` containing N criteria.
2. The conditional edge `dispatch_evaluators` returns a list of `Send("evaluate_criterion", payload)` items — one per criterion.
3. LangGraph executes all evaluators concurrently. Each independently retrieves chart evidence for its criterion via the patient's `ChartRetriever`, then produces a `CriterionEvaluation` via an LLM with structured output.
4. The results merge into the central `evaluations` list (state field uses `Annotated[list, operator.add]`).
5. The reducer assembles a final `EvidenceMap` from those evaluations.

This pattern matters because:
- It scales naturally as policy criteria grow.
- Each evaluator is independent — a single criterion's evaluation cannot bleed into another's.
- Failures in one evaluator (`gap_description="evaluator_error: ..."`) don't block the rest.

## Two-Layer Citation Defense

The most dangerous failure mode for a clinical drafting agent is an LLM that fabricates evidence — quoting a lab value the patient never had, or citing a chart entry that doesn't exist. We defend in two layers:

**Layer 1: Prompt discipline.** The evidence evaluator and letter drafter prompts both demand bracketed `[entry_id]` citations and instruct the model to omit citations rather than invent them. The drafter is also told that paraphrased quotes will be rejected.

**Layer 2: Deterministic verifier.** Every citation in the final draft is checked against the chart retriever's index:
- The `entry_id` must exist.
- The cited `quote` must appear in the entry text (whitespace-normalized substring match).
- Loose tolerance: if at least 80% of the substantive words in the quote appear in the entry, we accept it (handles minor punctuation rewording).

If any citation fails, the verifier flags it, and the graph cycles back to the drafter with a corrective hint listing the failed citations. The cycle is bounded by `MAX_VERIFIER_CYCLES`. Exceeded budget routes to clinician review with the failure log surfaced.

Without Layer 2, a prompt regression could silently produce fabricated citations that look authoritative. With Layer 2 in place, the worst Layer 1 can do is get rejected by Layer 2.

## Decision Gate

The function `_decide_route` is the policy enforcement point. Given a fully populated `EvidenceMap`, it returns one of three routes:

- `draft` — required criteria all met at acceptable confidence; alternative groups have at least one met. Proceed directly to the letter drafter.
- `review_first` — at least one required criterion is `partial` or `unclear`, or low-confidence `met`. The pre-draft review HITL fires.
- `deny_first` — at least one required criterion is high-confidence `not_met`. The pre-draft review HITL fires and the UI surfaces the likely-deny posture.

This is intentionally deterministic. The LLM's job is to evaluate the evidence; the gate is policy. Adjusting confidence thresholds means editing `_decide_route` — a code review, not a prompt change.

## State Model

`AgentState` is a `TypedDict` with Pydantic models embedded as field types. LangGraph's MemorySaver pickles the dict at each node boundary; Pydantic models serialize via `model_dump()` and rebuild cleanly. The `evaluations` field uses `Annotated[list, operator.add]` so the parallel evaluators can write to it without lock contention.

The chart retriever (Chroma + onnxruntime) is heavy and not picklable, so we keep it in a process-level cache (`_chart_retrievers`) keyed by patient_id. Only lightweight Pydantic models live in state.

## HITL Implementation

Two LangGraph interrupts:

```python
return g.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["pre_draft_review", "final_approval"],
)
```

The `final_approval` interrupt is mandatory — every successful run pauses there before exit, regardless of how clean the evidence map was. There is no path that produces a deliverable .docx without a clinician's explicit approval.

The `pre_draft_review` interrupt only triggers when the decision gate returned `review_first` or `deny_first`. When the verifier cycle budget is exceeded, the flow also routes here so the clinician can adjudicate the unresolvable case.

In production, replace `MemorySaver` with a persistent checkpointer (Postgres, Redis) so a paused case survives a process restart.

## Patient Isolation

The chart retriever is created fresh per patient and seeded only with that patient's chart entries. The agent never has access to other patients' data within a session. The retriever cache is per-process — if the deployment shares a process across requests, the cache survives but each entry is still patient-scoped.

This is the HIPAA minimum-necessary principle enforced in code: even with bugs, the agent cannot accidentally cite another patient's lab value.

## Failure Modes & Fallbacks

| Failure | Behavior |
|---|---|
| Anthropic API error in `policy_node` | Records `criteria_extraction_failed` audit event; returns to graph with errors set; UI shows the error and allows retry |
| Anthropic API error in `evaluate_criterion` | Emits an `unclear` evaluation with confidence 0.2 and a `gap_description` of "evaluator failed; clinician review required". Other parallel evaluators are unaffected. |
| Anthropic API error in `draft_letter_node` | Falls back to a deterministic letter template that still includes the evidence map; clinician can edit at the final-approval HITL. |
| Verifier rejects every redraft attempt | Routes to `pre_draft_review` with the failure log. Clinician sees what the agent couldn't substantiate. |
| `policy_id` does not exist in `data/policies/` | `policy_node` records `policy_not_found` error; graph exits via finalize with errors set. |
| `patient_id` does not exist | `intake_node` records `chart_not_found` error; graph exits early. |

## Observability

Every node emits a JSONL audit row via `tools/audit_log.py`. Entries have a stable shape `{case_id, ts, actor, event, details}` and the `details` field is PHI-redacted before persistence. The audit log is the single source of truth for "what did the agent decide and why" — surface it in your SIEM for compliance review.

LangSmith tracing is supported but **disabled by default**. Do not enable on real PHI without verifying your BAA terms.

## What This Is Not

- **Not a substitute for clinical judgment.** The agent maps evidence to criteria; it does not decide what therapy a patient should receive.
- **Not a payer submission tool.** The deliverable is a downloadable .docx the clinician submits through their existing PA portal or fax.
- **Not a FHIR ingestion engine.** Chart input is a Pydantic model. A real EHR adapter is out of scope; the model is structured to accept FHIR-shaped data trivially.
- **Not appeal handling.** Initial PA only. Denial appeals are listed under future enhancements.
- **Not HIPAA-compliant out of the box.** It's HIPAA-shaped — the architecture supports a compliant deployment, but the actual compliance work (BAAs with Anthropic, Railway/AWS, etc.; encryption at rest; access controls; signed audit logs) is the deployer's responsibility.
