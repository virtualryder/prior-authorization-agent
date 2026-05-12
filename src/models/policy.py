"""
Payer medical-policy domain model.

A `Policy` represents the payer's coverage criteria for a specific therapy
(drug, imaging study, DME item, or procedure). Modeled on the structure used
by real payer policy libraries (Anthem, UHC, BCBS, Aetna): policy ID, effective
date, indication scope, list of structured criteria, supporting literature.

The agent treats criteria as the atomic unit of evidence retrieval — each
criterion fans out to a separate retrieval over the patient chart.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


CriterionType = Literal["required", "must_have", "alternative", "informational"]


class Criterion(BaseModel):
    """A single coverage criterion that must be evidenced in the chart."""

    id: str = Field(description="Stable criterion ID within the policy, e.g. 'C1'")
    description: str = Field(description="Human-readable criterion text")
    type: CriterionType = Field(
        default="required",
        description=(
            "required/must_have = blocking; alternative = one of a group must be met; "
            "informational = supporting context only, not blocking"
        ),
    )
    evidence_examples: list[str] = Field(
        default_factory=list,
        description="Concrete examples of what evidence could satisfy this criterion",
    )
    alt_group: str | None = Field(
        default=None,
        description="For 'alternative' criteria, the group ID — only ONE in a group must be met",
    )


class Policy(BaseModel):
    """A payer's medical policy for a specific therapy."""

    policy_id: str = Field(description="Payer's internal policy ID")
    payer_name: str = Field(description="Payer name (e.g. 'Horizon Health Plan')")
    title: str = Field(description="Policy title")
    therapy_name: str = Field(description="The therapy this policy governs")
    therapy_codes: list[str] = Field(
        default_factory=list,
        description="NDC, HCPCS, CPT, or ICD codes this policy applies to",
    )
    indications: list[str] = Field(
        default_factory=list,
        description="Approved indications (ICD-10 descriptions)",
    )
    effective_date: str = Field(description="ISO date the policy became effective")
    last_reviewed: str = Field(description="ISO date of most recent payer review")
    criteria: list[Criterion]
    supporting_literature: list[str] = Field(
        default_factory=list,
        description="Citations to clinical literature the policy is based on",
    )
    source_path: str | None = Field(
        default=None,
        description="Filesystem path or URL to the source document",
    )

    @property
    def required_criteria(self) -> list[Criterion]:
        return [c for c in self.criteria if c.type in ("required", "must_have")]

    @property
    def alternative_groups(self) -> dict[str, list[Criterion]]:
        """Group alternative criteria by their `alt_group` id."""
        groups: dict[str, list[Criterion]] = {}
        for c in self.criteria:
            if c.type == "alternative" and c.alt_group:
                groups.setdefault(c.alt_group, []).append(c)
        return groups
