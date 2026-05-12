"""
LangGraph wiring for the Prior Authorization agent.

Architecture (showcases patterns the 311 agent doesn't have):

  intake
    │
    ▼
  policy                       ← LLM extracts structured Policy via Pydantic
    │
    │ (Send fan-out, one per criterion)
    ▼
  evaluate_criterion × N       ← MAP: parallel LLM evaluators
    │
    ▼
  reduce                       ← REDUCE: assemble EvidenceMap
    │
    ▼
  decision_rationale           ← LLM summarizes the route
    │
    │ (conditional: decision_route)
    ├─► draft ─────────────────┐
    ├─► pre_draft_review (INTERRUPT)
    │       │
    │       ▼
    │     draft_letter         ← LLM produces PA letter (structured)
    │       │
    │       ▼
    │     verify_citations     ← DETERMINISTIC verifier
    │       │
    │       │ (conditional)
    │       ├─► render ─────────┐
    │       ├─► redraft (loop, bounded by MAX_VERIFIER_CYCLES)
    │       │      │
    │       │      └─► draft_letter (cycle back)
    │       │
    │       └─► fallback_review (verifier cycle budget exceeded)
    │
    ▼
  render_letter                ← python-docx renders the final .docx
    │
    ▼
  final_approval (INTERRUPT)   ← Mandatory clinician HITL before delivery
    │
    ▼
  finalize → END

Why this matters for the portfolio:
  - Map-reduce via Send: this is the LangGraph pattern hiring panels ask about.
  - Verifier cycle: the agent self-checks its citations and redrafts if any
    fail, bounded by MAX_VERIFIER_CYCLES to prevent infinite loops.
  - Two HITL interrupts (pre-draft + final approval) demonstrate that even
    "agentic" systems can be designed to never auto-submit in regulated
    domains.
  - The decision gate is deterministic policy, not an LLM judgment call.
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import AgentState


# ── Conditional edge resolvers ──────────────────────────────────────────────

def _route_decision(state: AgentState) -> str:
    """After decision_rationale, route based on decision_route."""
    route = state.get("decision_route")
    if route == "draft":
        return "draft_letter"
    return "pre_draft_review"


def _post_review_router(state: AgentState) -> str:
    """
    After the clinician's pre-draft review decision is set, decide whether
    to proceed with drafting. We treat a 'rejected' decision as terminal.
    """
    decision = state.get("review", {}).get("decision")
    if decision == "rejected":
        return "finalize"
    return "draft_letter"


# ── Graph builder ───────────────────────────────────────────────────────────

def build_graph(use_checkpointer: bool = True):
    """
    Assemble and compile the agent graph.

    Parameters
    ----------
    use_checkpointer : if True, attach an in-memory checkpointer so HITL
        interrupts work. Set False for stateless smoke tests.
    """
    g = StateGraph(AgentState)

    # Register nodes
    g.add_node("intake", nodes.intake_node)
    g.add_node("policy", nodes.policy_node)
    g.add_node("evaluate_criterion", nodes.evaluate_criterion)
    g.add_node("reduce", nodes.reduce_node)
    g.add_node("decision_rationale", nodes.decision_rationale_node)
    g.add_node("pre_draft_review", nodes.pre_draft_review_node)
    g.add_node("draft_letter", nodes.draft_letter_node)
    g.add_node("verify_citations", nodes.verify_citations_node)
    g.add_node("render_letter", nodes.render_letter_node)
    g.add_node("final_approval", nodes.final_approval_node)
    g.add_node("finalize", nodes.finalize_node)

    # ── Edges ───────────────────────────────────────────────────────────────
    g.add_edge(START, "intake")
    g.add_edge("intake", "policy")

    # Map fan-out: dispatch one evaluator per criterion.
    g.add_conditional_edges(
        "policy",
        nodes.dispatch_evaluators,
        ["evaluate_criterion"],
    )

    # All evaluator branches merge into reduce.
    g.add_edge("evaluate_criterion", "reduce")
    g.add_edge("reduce", "decision_rationale")

    # Conditional: draft directly OR route to pre-draft clinician review.
    g.add_conditional_edges(
        "decision_rationale",
        _route_decision,
        {"draft_letter": "draft_letter", "pre_draft_review": "pre_draft_review"},
    )

    # After clinician decision, conditionally continue or terminate.
    g.add_conditional_edges(
        "pre_draft_review",
        _post_review_router,
        {"draft_letter": "draft_letter", "finalize": "finalize"},
    )

    # Drafter → verifier → render OR redraft OR fallback to clinician review
    g.add_edge("draft_letter", "verify_citations")
    g.add_conditional_edges(
        "verify_citations",
        nodes._verifier_router,
        {
            "render": "render_letter",
            "redraft": "draft_letter",
            "fallback_review": "pre_draft_review",
        },
    )

    # After render, mandatory final clinician approval.
    g.add_edge("render_letter", "final_approval")
    g.add_edge("final_approval", "finalize")
    g.add_edge("finalize", END)

    checkpointer = MemorySaver() if use_checkpointer else None
    return g.compile(
        checkpointer=checkpointer,
        # Hard HITL interrupts: pre-draft review (if needed) and final approval.
        interrupt_before=["pre_draft_review", "final_approval"] if use_checkpointer else [],
    )
