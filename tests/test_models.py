"""
Pydantic model validation tests.

Deterministic — no API key required. Ensures the chart, policy, and PA letter
models accept the fixture data, and that the helper properties (required_met,
overall_status) behave as documented.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.config import PATIENTS_DIR
from src.models.chart import PatientChart
from src.models.pa_letter import (
    ChartCitation,
    CriterionEvaluation,
    EvidenceMap,
    TherapyRequest,
)
from src.models.policy import Criterion, Policy


# ── PatientChart ────────────────────────────────────────────────────────────

def test_all_fixture_charts_validate_against_pydantic():
    for path in sorted(PATIENTS_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data.pop("_comment", None)
        chart = PatientChart(**data)
        # Sanity: each chart has at least one condition and at least one entry
        assert chart.conditions, f"{path.name}: no conditions"
        assert chart.all_entries(), f"{path.name}: no flattened entries"


def test_chart_all_entries_format():
    path = PATIENTS_DIR / "patient_001_oncology.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("_comment", None)
    chart = PatientChart(**data)
    entries = chart.all_entries()
    # Each entry is (entry_id, kind, text)
    for entry_id, kind, text in entries:
        assert isinstance(entry_id, str) and entry_id
        assert isinstance(kind, str) and kind
        assert isinstance(text, str) and text


# ── Policy / Criterion ──────────────────────────────────────────────────────

def test_policy_required_criteria_filter():
    crits = [
        Criterion(id="C1", description="A", type="required"),
        Criterion(id="C2", description="B", type="must_have"),
        Criterion(id="C3", description="C", type="informational"),
    ]
    p = Policy(
        policy_id="X-1", payer_name="Acme", title="t", therapy_name="t",
        effective_date="2026-01-01", last_reviewed="2026-01-01",
        criteria=crits,
    )
    assert {c.id for c in p.required_criteria} == {"C1", "C2"}


def test_policy_alternative_groups():
    crits = [
        Criterion(id="A1", description="alt 1", type="alternative", alt_group="G1"),
        Criterion(id="A2", description="alt 2", type="alternative", alt_group="G1"),
        Criterion(id="B1", description="alt 3", type="alternative", alt_group="G2"),
    ]
    p = Policy(
        policy_id="X-2", payer_name="Acme", title="t", therapy_name="t",
        effective_date="2026-01-01", last_reviewed="2026-01-01",
        criteria=crits,
    )
    groups = p.alternative_groups
    assert set(groups.keys()) == {"G1", "G2"}
    assert len(groups["G1"]) == 2


# ── EvidenceMap routing ─────────────────────────────────────────────────────

def _eval(id: str, type_: str, status: str, conf: float = 0.9) -> CriterionEvaluation:
    return CriterionEvaluation(
        criterion_id=id, criterion_description=f"desc {id}",
        criterion_type=type_, status=status, confidence=conf,
        rationale="test", citations=[],
    )


def _request() -> TherapyRequest:
    return TherapyRequest(
        therapy_name="t", indication="i", patient_id="P", payer_id="pol",
        prescribing_provider="Dr X",
    )


def test_evidence_map_required_met_true_when_all_required_met():
    em = EvidenceMap(
        request=_request(), policy_id="P", policy_title="T",
        evaluations=[_eval("C1", "required", "met"), _eval("C2", "must_have", "met")],
    )
    assert em.required_met is True
    assert em.overall_status == "ready_to_draft"


def test_evidence_map_likely_deny_on_high_confidence_not_met():
    em = EvidenceMap(
        request=_request(), policy_id="P", policy_title="T",
        evaluations=[
            _eval("C1", "required", "met"),
            _eval("C2", "required", "not_met", conf=0.9),
        ],
    )
    assert em.required_met is False
    assert em.overall_status == "likely_deny"


def test_evidence_map_needs_review_on_partial():
    em = EvidenceMap(
        request=_request(), policy_id="P", policy_title="T",
        evaluations=[
            _eval("C1", "required", "met"),
            _eval("C2", "required", "partial", conf=0.6),
        ],
    )
    assert em.overall_status == "needs_review"


# ── ChartCitation ───────────────────────────────────────────────────────────

def test_chart_citation_validates():
    c = ChartCitation(entry_id="LAB-001", quote="x", relevance="y")
    assert c.entry_id == "LAB-001"
