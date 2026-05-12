# Agent Workflow — Node-by-Node Reference

Each section describes one node: what it reads, what it writes, what tools it calls, and what determines where the graph goes next.

## `intake_node`

**Reads:** `request.patient_id`

**Writes:** `case_id`, `chart`, `verifier_cycle=0`, audit entry

**Tools called:** `ChartRetriever.from_patient_id` (caches the patient's chart retriever for the rest of the run)

**LLM calls:** none

Generates a case ID, loads the patient chart from `data/patients/<file>.json`, warms the chart retriever. On `FileNotFoundError`, records an error and exits gracefully.

**Next:** `policy_node`.

---

## `policy_node`

**Reads:** `request.payer_id`

**Writes:** `policy: Policy`, `pending_criteria: list[Criterion]`, audit entry

**Tools called:** `PolicyRetriever.load_full_policy`

**LLM calls:** `claude-sonnet-4-5` with `CRITERIA_EXTRACTOR_SYSTEM` prompt, bound to `Policy` Pydantic.

Loads the full markdown of the payer's policy and asks the LLM to extract a structured Policy with a typed list of criteria. On failure, records `criteria_extraction_failed` and surfaces an error.

**Next:** Conditional edge `dispatch_evaluators` fans out one `evaluate_criterion` invocation per criterion in `pending_criteria`.

---

## `dispatch_evaluators` (conditional edge)

**Reads:** `pending_criteria`, `request.patient_id`, `case_id`

**Writes:** Returns a list of `Send("evaluate_criterion", payload)` objects for LangGraph to dispatch in parallel.

This is the map step of map-reduce. Each `Send` payload contains the single criterion to evaluate plus identifiers for the cache lookup.

---

## `evaluate_criterion` (×N, parallel)

**Reads:** payload `{case_id, criterion, patient_id}` and the cached `ChartRetriever`

**Writes:** `evaluations: [CriterionEvaluation]` (merged via `operator.add`), audit entry per criterion

**Tools called:** `ChartRetriever.search` for top-5 chart entries relevant to this criterion

**LLM calls:** `claude-sonnet-4-5` with `EVIDENCE_EVALUATOR_SYSTEM`, bound to `CriterionEvaluation` Pydantic.

Retrieves the top-5 chart entries for this criterion via vector search, builds a prompt that exposes those entries with bracketed `[entry_id]` IDs, and asks the LLM to produce a structured evaluation with citations. On API failure, emits an "unclear" evaluation with confidence 0.2 so the parallel siblings can continue.

**Next:** All evaluator branches converge on `reduce_node`.

---

## `reduce_node`

**Reads:** `policy`, `request`, `evaluations`

**Writes:** `evidence_map: EvidenceMap`, `decision_route: 'draft' | 'review_first' | 'deny_first'`, audit entry

**Tools called:** none

**LLM calls:** none

The reduce step: assembles the parallel evaluation results into a single `EvidenceMap` (ordered by the policy's original criterion order), then runs `_decide_route` to compute the deterministic decision route.

**Next:** `decision_rationale_node`.

---

## `decision_rationale_node`

**Reads:** `evidence_map`, `decision_route`

**Writes:** `final_message`, audit entry

**Tools called:** none

**LLM calls:** `claude-sonnet-4-5` with `DECISION_RATIONALE_SYSTEM`, free text.

Produces a short paragraph summarizing the agent's findings and route for the reviewer queue. Cosmetic only — does not change the route. Has a deterministic fallback message on API failure.

**Next:** Conditional edge `_route_decision`:
- `decision_route == "draft"` → `draft_letter`
- otherwise → `pre_draft_review`

---

## `pre_draft_review_node`

**Reads:** `decision_route`, `evidence_map`

**Writes:** audit entry (the node body itself doesn't execute until resumed — `interrupt_before` pauses upstream)

**Tools called:** none

**LLM calls:** none

LangGraph's `interrupt_before=["pre_draft_review"]` pauses execution before this node. The Streamlit UI inspects `graph.get_state(config).next`, surfaces the case in the reviewer panel, and submits the clinician's decision via `graph.update_state(config, {"review": {...}})` before resuming with `graph.invoke(None, config=config)`.

**Next:** Conditional edge `_post_review_router`:
- `review.decision == "rejected"` → `finalize`
- otherwise → `draft_letter`

---

## `draft_letter_node`

**Reads:** `evidence_map`, `request`, `policy.payer_name`, `verifier_cycle`, `verifier.unsupported_citations` (if redrafting)

**Writes:** `letter_draft: PALetter`, audit entry

**Tools called:** none

**LLM calls:** `claude-sonnet-4-5` with `LETTER_DRAFTER_SYSTEM`, bound to `PALetter` Pydantic.

Drafts the PA letter — Re: line, Patient and Treatment Summary section, Medical Necessity section (citing chart entries inline via `[entry-id]`), Alternative Criteria Met (if applicable), Conclusion and Request.

If this is a redraft (verifier failed in a previous cycle), the prompt is augmented with `IMPORTANT: A previous draft contained UNSUPPORTED citations. Do NOT cite the following again unless you can quote text that actually appears verbatim in the entry: ...`.

On API failure, falls back to a deterministic letter template using the evidence map directly.

**Next:** `verify_citations_node`.

---

## `verify_citations_node`

**Reads:** `letter_draft`, `verifier_cycle`, the cached chart retriever

**Writes:** `verifier: {passed, unsupported_citations, cycle}`, `verifier_cycle++`, audit entry

**Tools called:** `verifier_module.verify_letter_citations` (deterministic)

**LLM calls:** none

Iterates every citation in every evaluation of the draft. For each: confirm the `entry_id` exists in the chart retriever, confirm the cited `quote` appears (whitespace-normalized substring match, or 80%+ of substantive words present). Failures are collected with a reason string.

**Next:** Conditional edge `_verifier_router`:
- `passed=True` → `render_letter`
- `verifier_cycle >= MAX_VERIFIER_CYCLES` → `pre_draft_review` (fallback)
- otherwise → `draft_letter` (redraft with corrective hint)

---

## `render_letter_node`

**Reads:** `letter_draft`, `case_id`

**Writes:** `letter_docx: bytes`, audit entry

**Tools called:** `letter_writer.render_letter` (python-docx)

**LLM calls:** none

Renders the structured `PALetter` to a polished .docx with letterhead, formatted sections, an evidence-map table, and a signature block. Persists the file to `data/output/PA_letter_<case_id>.docx`.

**Next:** `final_approval_node`.

---

## `final_approval_node`

**Reads:** all state

**Writes:** audit entry (node body doesn't execute until resumed)

**Tools called:** none

**LLM calls:** none

The mandatory HITL gate. `interrupt_before=["final_approval"]` pauses every successful run here. The UI surfaces the .docx download and a final approve/edit/reject control. The graph cannot exit this node without an explicit decision in `review`.

**Next:** `finalize_node`.

---

## `finalize_node`

**Reads:** `request`, `case_id`, `policy.policy_id`

**Writes:** `final_message`, audit entry

**Tools called:** none

**LLM calls:** none

Composes the final UI message confirming the letter is ready, lists the output filename, and reminds the clinician that the agent does not auto-submit — they must submit via the payer portal or fax themselves.

**Next:** `END`.
