"""
Prior Authorization domain model — request, evaluations, letter.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


EvaluationStatus = Literal["met", "partial", "not_met", "unclear"]


# ── Request ──────────────────────────────────────────────────────────────────

class TherapyRequest(BaseModel):
    """The therapy the clinician is requesting prior authorization for."""

    therapy_name: str
    therapy_codes: list[str] = Field(default_factory=list)
    dose: str | None = None
    frequency: str | None = None
    duration: str | None = None
    indication: str = Field(description="ICD-10 description")
    indication_codes: list[str] = Field(default_factory=list)
    patient_id: str
    payer_id: str = Field(description="Payer identifier (matches data/policies/*)")
    prescribing_provider: str
    clinical_rationale: str = Field(
        default="",
        description="Free-text rationale from the clinician — passed to the drafter",
    )


# ── Evaluation ───────────────────────────────────────────────────────────────

class ChartCitation(BaseModel):
    """A single citation back to a patient chart entry."""

    entry_id: str = Field(description="Chart entry_id — must resolve in source")
    quote: str = Field(description="Short verbatim excerpt from the entry")
    relevance: str = Field(description="One-sentence why this evidences the criterion")


class CriterionEvaluation(BaseModel):
    """How well one policy criterion is evidenced by the patient's chart."""

    criterion_id: str
    criterion_description: str
    criterion_type: str = Field(
        description="required | must_have | alternative | informational"
    )
    status: EvaluationStatus
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    citations: list[ChartCitation] = Field(default_factory=list)
    gap_description: str | None = Field(
        default=None,
        description="If status != 'met', what evidence is missing or what's needed",
    )


class EvidenceMap(BaseModel):
    """All criterion evaluations rolled up into a single map for the drafter."""

    request: TherapyRequest
    policy_id: str
    policy_title: str
    evaluations: list[CriterionEvaluation]

    @property
    def required_met(self) -> bool:
        return all(
            e.status == "met"
            for e in self.evaluations
            if e.criterion_type in ("required", "must_have")
        )

    @property
    def overall_status(self) -> Literal["ready_to_draft", "needs_review", "likely_deny"]:
        if self.required_met:
            return "ready_to_draft"
        # If at least one required criterion is "not_met" with high confidence,
        # the case is likely_deny and the clinician should know before drafting.
        for e in self.evaluations:
            if (
                e.criterion_type in ("required", "must_have")
                and e.status == "not_met"
                and e.confidence >= 0.7
            ):
                return "likely_deny"
        return "needs_review"


# ── Letter ───────────────────────────────────────────────────────────────────

class LetterSection(BaseModel):
    """A discrete section of the PA letter body."""

    heading: str
    body: str = Field(description="Plain prose; the writer renders as paragraphs")


class PALetter(BaseModel):
    """The fully drafted prior authorization letter prior to clinician approval."""

    request: TherapyRequest
    payer_name: str
    policy_id: str
    addressee: str = Field(
        default="Prior Authorization Department",
        description="Recipient line on the letter",
    )
    subject: str = Field(description="Subject / Re: line")
    sections: list[LetterSection]
    evidence_map: EvidenceMap
    closing_signature_line: str = Field(
        default="",
        description="Provider name + credentials + NPI to print under signature",
    )

    @property
    def all_chart_citations(self) -> list[ChartCitation]:
        """Flatten every chart citation referenced across all evaluations."""
        return [c for ev in self.evidence_map.evaluations for c in ev.citations]
