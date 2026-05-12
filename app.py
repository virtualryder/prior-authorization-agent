"""
Streamlit demo for the Prior Authorization Drafting Agent.

Two columns:
  • Left  — Clinician/requester view: PA request form, sample picker,
            decision summary, final .docx download
  • Right — Operator/reasoning view: evidence map table, verifier results,
            audit trail, HITL approval panels

Two HITL interrupts are wired:
  1. pre_draft_review — fires when required criteria aren't fully met
  2. final_approval — mandatory before any letter is delivered

The graph never auto-submits to a payer. The clinician downloads the .docx
and submits it themselves via their PA portal or fax.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from src.agent.graph import build_graph
from src.config import SAMPLE_REQUESTS_DIR
from src.models.pa_letter import TherapyRequest


# ── Page setup ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Prior Authorization Agent",
    layout="wide",
    page_icon=":pill:",
)
st.title("Prior Authorization Drafting Agent")
st.caption(
    "Map-reduce LangGraph agent for payer policy → patient chart → drafted PA letter. "
    "Anthropic Claude · Chroma · python-docx · two mandatory HITL gates · "
    "deterministic citation verifier · zero auto-submit."
)

# ── Session state ───────────────────────────────────────────────────────────

if "graph" not in st.session_state:
    st.session_state.graph = build_graph(use_checkpointer=True)
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"thread-{uuid.uuid4().hex[:8]}"
if "state" not in st.session_state:
    st.session_state.state = None
if "phase" not in st.session_state:
    st.session_state.phase = "idle"  # idle | running | pre_review | final_review | done


def _reset() -> None:
    st.session_state.thread_id = f"thread-{uuid.uuid4().hex[:8]}"
    st.session_state.state = None
    st.session_state.phase = "idle"


def _cfg() -> dict:
    return {"configurable": {"thread_id": st.session_state.thread_id}}


def _refresh_state() -> None:
    snap = st.session_state.graph.get_state(_cfg())
    st.session_state.state = snap.values
    next_nodes = snap.next or ()
    if "pre_draft_review" in next_nodes:
        st.session_state.phase = "pre_review"
    elif "final_approval" in next_nodes:
        st.session_state.phase = "final_review"
    elif not next_nodes:
        st.session_state.phase = "done"


def _run(initial: dict) -> None:
    g = st.session_state.graph
    g.invoke(initial, config=_cfg())
    _refresh_state()


def _resume(update: dict | None = None) -> None:
    g = st.session_state.graph
    if update:
        g.update_state(_cfg(), update)
    g.invoke(None, config=_cfg())
    _refresh_state()


# ── Sample loader ───────────────────────────────────────────────────────────

@st.cache_data
def _load_samples() -> list[dict]:
    path: Path = SAMPLE_REQUESTS_DIR / "sample_requests.json"
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)["samples"]


# ── Layout ──────────────────────────────────────────────────────────────────

left, right = st.columns([5, 7], gap="large")


# ─────────── REQUEST PANE ────────────────────────────────────────────────

with left:
    st.subheader("PA request")

    samples = _load_samples()
    sample_labels = ["— Pick a sample —"] + [s["label"] for s in samples]
    picked = st.selectbox("Try a sample PA request", sample_labels, index=0)
    chosen = next((s for s in samples if s["label"] == picked), None)

    if chosen:
        st.info(f"**Expected outcome:** {chosen['expected_outcome']}")

    with st.form("intake", clear_on_submit=False):
        req = chosen["request"] if chosen else {}
        therapy = st.text_input("Therapy", value=req.get("therapy_name", ""))
        codes = st.text_input("Therapy codes (comma-separated)",
                              value=", ".join(req.get("therapy_codes", [])))
        c1, c2 = st.columns(2)
        with c1:
            dose = st.text_input("Dose", value=req.get("dose", "") or "")
            indication = st.text_input("Indication", value=req.get("indication", ""))
            patient_id = st.text_input("Patient ID (MRN)", value=req.get("patient_id", ""))
        with c2:
            freq = st.text_input("Frequency", value=req.get("frequency", "") or "")
            icd10s = st.text_input("ICD-10 codes (comma-separated)",
                                   value=", ".join(req.get("indication_codes", [])))
            payer = st.text_input("Payer policy ID",
                                  value=req.get("payer_id", ""),
                                  help="Matches the filename stem under data/policies/")
        provider = st.text_input("Prescribing provider",
                                 value=req.get("prescribing_provider", ""))
        rationale = st.text_area("Clinical rationale", value=req.get("clinical_rationale", ""),
                                 height=100)
        submitted = st.form_submit_button("Submit PA request", use_container_width=True)

    if submitted:
        _reset()
        st.session_state.phase = "running"
        request = TherapyRequest(
            therapy_name=therapy,
            therapy_codes=[c.strip() for c in codes.split(",") if c.strip()],
            dose=dose or None,
            frequency=freq or None,
            indication=indication,
            indication_codes=[c.strip() for c in icd10s.split(",") if c.strip()],
            patient_id=patient_id,
            payer_id=payer,
            prescribing_provider=provider,
            clinical_rationale=rationale,
        )
        with st.spinner("Agent extracting policy criteria, retrieving chart evidence, evaluating…"):
            _run({"request": request})
        st.rerun()

    # ── Decision summary & final response ──────────────────────────────────
    state = st.session_state.state or {}
    if state:
        st.divider()
        st.markdown("**Agent decision summary**")
        final = state.get("final_message", "")
        if final:
            st.info(final)

        # When fully done, surface the .docx download.
        if st.session_state.phase == "done" and state.get("letter_docx"):
            st.success("Letter approved by clinician. Ready for download.")
            st.download_button(
                "Download PA letter (.docx)",
                data=state["letter_docx"],
                file_name=f"PA_letter_{state.get('case_id','case')}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
            )


# ─────────── OPERATOR / REASONING PANE ───────────────────────────────────

with right:
    st.subheader("Reasoning trace")

    state = st.session_state.state
    if not state:
        st.info("Submit a PA request to see the agent's evidence map and reasoning.")
    else:
        case_id = state.get("case_id", "—")
        st.caption(
            f"Case ID: `{case_id}`   ·   Thread: `{st.session_state.thread_id}`   ·   "
            f"Phase: `{st.session_state.phase}`"
        )

        # ── Pre-draft HITL ─────────────────────────────────────────────────
        if st.session_state.phase == "pre_review":
            route = state.get("decision_route", "review")
            st.warning(
                f"**Clinician review required before drafting** — route: `{route}`. "
                f"Review the evidence map below, then approve, edit, or reject."
            )
            with st.expander("Pre-draft reviewer controls", expanded=True):
                decision = st.radio("Decision", ["approved", "edit", "rejected"],
                                    horizontal=True, key="pre_review_decision")
                notes = st.text_area("Reviewer notes (optional)", key="pre_notes")
                if st.button("Submit pre-draft decision", type="primary"):
                    with st.spinner("Resuming agent…"):
                        _resume({"review": {"required": True, "decision": decision,
                                            "reviewer_notes": notes}})
                    st.rerun()

        # ── Final-approval HITL ────────────────────────────────────────────
        elif st.session_state.phase == "final_review":
            st.warning(
                "**Final clinician approval required** — the letter has been "
                "drafted, citations verified, and rendered to .docx. Review and "
                "approve, edit, or reject before download."
            )
            verifier = state.get("verifier", {})
            if verifier.get("passed"):
                st.success("✓ All chart citations resolved against source entries.")
            with st.expander("Final reviewer controls", expanded=True):
                decision = st.radio("Decision", ["approved", "edit", "rejected"],
                                    horizontal=True, key="final_decision")
                notes = st.text_area("Reviewer notes (optional)", key="final_notes")
                if st.button("Submit final decision", type="primary"):
                    with st.spinner("Finalizing…"):
                        _resume({"review": {"required": True, "decision": decision,
                                            "reviewer_notes": notes}})
                    st.rerun()

        # ── Evidence map table ─────────────────────────────────────────────
        em = state.get("evidence_map")
        if em:
            st.markdown("#### Evidence map")
            rows = []
            for ev in em.evaluations:
                rows.append({
                    "Criterion": ev.criterion_id,
                    "Type": ev.criterion_type,
                    "Status": ev.status,
                    "Confidence": f"{ev.confidence:.2f}",
                    "Citations": len(ev.citations),
                    "Rationale": ev.rationale[:200],
                })
            df = pd.DataFrame(rows)
            st.dataframe(df, hide_index=True, use_container_width=True)

            # Expandable per-criterion details
            with st.expander("Per-criterion detail (citations, gaps)"):
                for ev in em.evaluations:
                    st.markdown(
                        f"**{ev.criterion_id}** ({ev.criterion_type}, *{ev.status}*, "
                        f"conf {ev.confidence:.2f}) — {ev.criterion_description}"
                    )
                    st.caption(ev.rationale)
                    if ev.citations:
                        for c in ev.citations:
                            st.write(f"  • `[{c.entry_id}]` \"{c.quote}\" — {c.relevance}")
                    if ev.gap_description:
                        st.warning(f"Gap: {ev.gap_description}")

        # ── Verifier result ────────────────────────────────────────────────
        verifier = state.get("verifier")
        if verifier:
            with st.expander(f"Citation verifier (cycle {verifier.get('cycle')})"):
                if verifier.get("passed"):
                    st.success("All citations resolved against source chart entries.")
                else:
                    st.error(f"{len(verifier.get('unsupported_citations', []))} unsupported citations found")
                    for u in verifier.get("unsupported_citations", []):
                        st.write(
                            f"  • Criterion {u['criterion_id']}, entry `{u['entry_id']}` — "
                            f"{u['reason']}"
                        )

        # ── Audit trail ────────────────────────────────────────────────────
        with st.expander(f"Audit trail ({len(state.get('audit_trail', []))} events)"):
            for e in state.get("audit_trail", []):
                st.write(
                    f"`{e.get('ts','')[:19]}`  **{e.get('actor')}** → `{e.get('event')}`"
                )
                if e.get("details"):
                    st.json(e["details"], expanded=False)
