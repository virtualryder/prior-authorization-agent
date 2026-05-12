"""
Patient chart domain model — FHIR-shaped subset.

Real EHR exports use FHIR R4 resources (Patient, Condition, MedicationRequest,
Observation, AllergyIntolerance, Procedure). We model a clinically-meaningful
subset that's rich enough to evidence PA criteria without the full FHIR
boilerplate (no `resourceType` wrappers, no Reference chains, no extensions).

These models are the single source of truth the agent retrieves over to
evidence policy criteria. Each chart entry has a stable `entry_id` so the
citation verifier can confirm a quoted citation exists in source.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ── Demographics ─────────────────────────────────────────────────────────────

class Patient(BaseModel):
    """Patient demographics. Treated as PHI — redact before logging."""

    patient_id: str = Field(description="Internal patient identifier (MRN-like)")
    name: str
    date_of_birth: str = Field(description="ISO date — full DOB, never logged")
    sex: Literal["male", "female", "other", "unknown"]
    weight_kg: float | None = None
    height_cm: float | None = None
    insurance_plan: str
    insurance_id: str = Field(description="Member ID — PHI; treat as sensitive")


# ── Clinical entries ─────────────────────────────────────────────────────────

class Condition(BaseModel):
    """An active or resolved diagnosis."""

    entry_id: str
    icd10: str = Field(description="ICD-10 code")
    description: str
    onset_date: str | None = None
    status: Literal["active", "resolved", "remission", "inactive"] = "active"


class LabResult(BaseModel):
    """A laboratory observation with value, units, and reference range."""

    entry_id: str
    loinc: str | None = Field(default=None, description="LOINC code if known")
    test_name: str
    value: float | str
    units: str | None = None
    reference_range: str | None = None
    flag: Literal["normal", "high", "low", "critical_high", "critical_low", "abnormal", "none"] = "none"
    collected_date: str
    notes: str | None = None


class Medication(BaseModel):
    """A medication the patient has been on (current or historical)."""

    entry_id: str
    rxnorm: str | None = None
    name: str
    dose: str | None = None
    route: str | None = None
    frequency: str | None = None
    start_date: str
    end_date: str | None = Field(default=None, description="None if still active")
    discontinuation_reason: str | None = Field(
        default=None,
        description="If discontinued: 'inefficacy', 'adverse_event', 'cost', 'patient_preference', etc.",
    )
    indication: str | None = None


class Procedure(BaseModel):
    """A procedure or therapy performed."""

    entry_id: str
    cpt: str | None = None
    name: str
    performed_date: str
    outcome: str | None = None


class Observation(BaseModel):
    """A non-lab observation (vitals, PASI score, BSA, AHI, performance status, etc.)."""

    entry_id: str
    name: str
    value: float | str
    units: str | None = None
    observed_date: str
    notes: str | None = None


class Allergy(BaseModel):
    """A documented allergy or intolerance."""

    entry_id: str
    substance: str
    reaction: str | None = None
    severity: Literal["mild", "moderate", "severe", "unknown"] = "unknown"
    onset_date: str | None = None


# ── Aggregate ────────────────────────────────────────────────────────────────

class PatientChart(BaseModel):
    """A patient's chart — all clinical data the agent can retrieve over."""

    patient: Patient
    conditions: list[Condition] = Field(default_factory=list)
    labs: list[LabResult] = Field(default_factory=list)
    medications: list[Medication] = Field(default_factory=list)
    procedures: list[Procedure] = Field(default_factory=list)
    observations: list[Observation] = Field(default_factory=list)
    allergies: list[Allergy] = Field(default_factory=list)
    clinical_notes: list[dict] = Field(
        default_factory=list,
        description="Free-text notes: [{entry_id, author, date, note_type, text}]",
    )

    def all_entries(self) -> list[tuple[str, str, str]]:
        """
        Flatten all chart entries to a list of (entry_id, kind, text) tuples
        used to seed the chart retriever's vector store.
        """
        out: list[tuple[str, str, str]] = []
        for c in self.conditions:
            out.append((c.entry_id, "condition",
                        f"Diagnosis: {c.description} ({c.icd10}); "
                        f"status {c.status}; onset {c.onset_date or 'unspecified'}"))
        for l in self.labs:
            out.append((l.entry_id, "lab",
                        f"Lab — {l.test_name}: {l.value} {l.units or ''} "
                        f"(flag: {l.flag}; ref: {l.reference_range or 'n/a'}; "
                        f"collected {l.collected_date})."
                        + (f" {l.notes}" if l.notes else "")))
        for m in self.medications:
            status = "active" if m.end_date is None else f"ended {m.end_date}"
            out.append((m.entry_id, "medication",
                        f"Medication: {m.name} {m.dose or ''} {m.frequency or ''} — "
                        f"start {m.start_date}, {status}. "
                        f"Indication: {m.indication or 'n/a'}. "
                        f"Discontinuation: {m.discontinuation_reason or 'n/a'}."))
        for p in self.procedures:
            out.append((p.entry_id, "procedure",
                        f"Procedure: {p.name} on {p.performed_date}. "
                        f"Outcome: {p.outcome or 'n/a'}."))
        for o in self.observations:
            out.append((o.entry_id, "observation",
                        f"Observation — {o.name}: {o.value} {o.units or ''} "
                        f"on {o.observed_date}." + (f" {o.notes}" if o.notes else "")))
        for a in self.allergies:
            out.append((a.entry_id, "allergy",
                        f"Allergy: {a.substance} ({a.severity}). "
                        f"Reaction: {a.reaction or 'n/a'}."))
        for n in self.clinical_notes:
            out.append((n["entry_id"], "clinical_note",
                        f"Clinical note ({n.get('note_type','progress')}, "
                        f"{n.get('date','')}, author {n.get('author','')}): "
                        f"{n.get('text','')}"))
        return out
