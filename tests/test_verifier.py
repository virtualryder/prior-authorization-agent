"""
Citation verifier tests — the most security-critical piece besides PHI.

The deterministic verifier guarantees that fabricated chart citations cannot
make it into a delivered letter. These tests lock that contract in.
"""

from __future__ import annotations

import pytest

from src.agent.verifier import verify_citation
from src.models.chart import (
    Condition,
    LabResult,
    Patient,
    PatientChart,
)
from src.models.pa_letter import ChartCitation
from src.tools.chart_retriever import ChartRetriever


@pytest.fixture
def retriever() -> ChartRetriever:
    chart = PatientChart(
        patient=Patient(
            patient_id="TEST-1", name="Test Patient",
            date_of_birth="1980-01-01", sex="other",
            insurance_plan="Test Plan", insurance_id="T-1",
        ),
        conditions=[
            Condition(entry_id="COND-001", icd10="C18.7",
                      description="Malignant neoplasm of sigmoid colon, metastatic"),
        ],
        labs=[
            LabResult(entry_id="LAB-005",
                      test_name="KRAS mutation testing — tumor tissue NGS panel",
                      value="KRAS G12D mutation detected",
                      collected_date="2025-09-15",
                      flag="abnormal"),
        ],
    )
    return ChartRetriever(chart)


def test_supported_citation_passes(retriever):
    c = ChartCitation(
        entry_id="LAB-005",
        quote="KRAS G12D mutation detected",
        relevance="Documents KRAS genotyping per criterion",
    )
    check = verify_citation(c, retriever)
    assert check.supported is True


def test_unknown_entry_id_fails(retriever):
    c = ChartCitation(
        entry_id="LAB-999",                    # does not exist
        quote="anything",
        relevance="...",
    )
    check = verify_citation(c, retriever)
    assert check.supported is False
    assert "does not exist" in check.reason


def test_fabricated_quote_fails(retriever):
    # entry_id is valid, but quote is fabricated
    c = ChartCitation(
        entry_id="LAB-005",
        quote="BRAF V600E mutation detected with high tumor mutational burden",
        relevance="...",
    )
    check = verify_citation(c, retriever)
    assert check.supported is False


def test_empty_quote_fails(retriever):
    c = ChartCitation(entry_id="LAB-005", quote="", relevance="...")
    check = verify_citation(c, retriever)
    assert check.supported is False


def test_loose_match_tolerance_for_minor_punctuation(retriever):
    # Same words, slight rewording — should still pass via the 80% words rule
    c = ChartCitation(
        entry_id="COND-001",
        quote="malignant neoplasm sigmoid colon metastatic",
        relevance="documents the diagnosis",
    )
    check = verify_citation(c, retriever)
    assert check.supported is True
