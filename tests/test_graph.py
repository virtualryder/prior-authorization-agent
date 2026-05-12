"""
End-to-end graph smoke tests.

Multiple nodes call Anthropic. These tests are skipped automatically if
ANTHROPIC_API_KEY is not set so the deterministic suites can still run in CI
without secrets.
"""

from __future__ import annotations

import os

import pytest

from src.agent.graph import build_graph
from src.models.pa_letter import TherapyRequest


pytestmark = pytest.mark.skipif(
    not os.getenv("ANTHROPIC_API_KEY"),
    reason="Live LLM tests require ANTHROPIC_API_KEY",
)


def _cfg(thread: str = "test"):
    return {"configurable": {"thread_id": thread}}


def test_clean_approval_path_pauses_at_final_approval() -> None:
    """
    Patient 001 has all criteria documented. The agent should bypass the
    pre-draft review interrupt, draft + verify, and pause at final_approval.
    """
    g = build_graph(use_checkpointer=True)
    cfg = _cfg("t1")
    g.invoke(
        {
            "request": TherapyRequest(
                therapy_name="Xelodix",
                indication="Metastatic colorectal cancer",
                indication_codes=["C18.7", "C78.7"],
                patient_id="MRN-100001",
                payer_id="horizon_health_xelodix",
                prescribing_provider="Dr. Singh, MD",
            )
        },
        config=cfg,
    )
    snap = g.get_state(cfg)
    # Should be paused at final_approval (interrupt_before)
    assert "final_approval" in (snap.next or ())
    state = snap.values
    assert state.get("evidence_map") is not None
    assert state.get("letter_docx"), "expected the letter to have been rendered before final approval"


def test_partial_criteria_pauses_at_pre_draft_review() -> None:
    """
    Patient 003 has only ONE failed systemic therapy; policy requires TWO.
    Decision gate should route to pre_draft_review.
    """
    g = build_graph(use_checkpointer=True)
    cfg = _cfg("t3")
    g.invoke(
        {
            "request": TherapyRequest(
                therapy_name="Plaquemab",
                indication="Moderate-to-severe chronic plaque psoriasis",
                indication_codes=["L40.0"],
                patient_id="MRN-100003",
                payer_id="meridian_specialty_plaquemab",
                prescribing_provider="Dr. Okwu, MD",
            )
        },
        config=cfg,
    )
    snap = g.get_state(cfg)
    assert "pre_draft_review" in (snap.next or ())
    assert snap.values.get("decision_route") in ("review_first", "deny_first")


def test_unknown_patient_records_error() -> None:
    g = build_graph(use_checkpointer=True)
    cfg = _cfg("t_unknown")
    g.invoke(
        {
            "request": TherapyRequest(
                therapy_name="X",
                indication="I",
                patient_id="MRN-NOPE",
                payer_id="horizon_health_xelodix",
                prescribing_provider="Dr X",
            )
        },
        config=cfg,
    )
    final = g.get_state(cfg).values
    assert final.get("errors")
    assert any("chart_not_found" in e for e in final["errors"])
