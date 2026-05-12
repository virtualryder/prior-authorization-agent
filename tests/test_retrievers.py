"""
Retriever smoke tests — policy + chart Chroma corpora.

These tests instantiate the retrievers from fixture data and confirm the
basic search contract works. Deterministic — no API key needed (Chroma's
default embedder runs locally via onnxruntime).
"""

from __future__ import annotations

import pytest

from src.config import POLICIES_DIR
from src.tools.chart_retriever import ChartRetriever
from src.tools.policy_retriever import PolicyRetriever


# ── Policy retriever ───────────────────────────────────────────────────────

def test_policy_retriever_seeds_all_fixture_policies():
    r = PolicyRetriever()
    expected = sorted(p.stem for p in POLICIES_DIR.glob("*.md"))
    # We don't expose the list of payer_ids directly, but loading each should work
    for payer_id in expected:
        full = r.load_full_policy(payer_id)
        assert full is not None
        assert len(full) > 100


def test_policy_search_returns_relevant_chunk():
    r = PolicyRetriever()
    matches = r.search(
        query="performance status ECOG documented",
        payer_id="horizon_health_xelodix",
        top_k=3,
    )
    assert matches, "expected at least one chunk to match an ECOG query"
    # The top hit should mention ECOG specifically
    assert any("ECOG" in m.text for m in matches)


def test_policy_search_isolates_payer():
    r = PolicyRetriever()
    matches = r.search(
        query="MRI brain contrast",
        payer_id="horizon_health_xelodix",   # wrong payer for an MRI query
        top_k=3,
    )
    # All matches must come from the requested payer, never bleed across
    assert all(m.payer_id == "horizon_health_xelodix" for m in matches)


# ── Chart retriever ────────────────────────────────────────────────────────

def test_chart_retriever_finds_known_entry_by_topic():
    r = ChartRetriever.from_patient_id("MRN-100001")
    matches = r.search(query="ECOG performance status oncology", top_k=3)
    assert matches
    assert any(m.entry_id == "OBS-001" for m in matches)


def test_chart_retriever_get_entry_resolves():
    r = ChartRetriever.from_patient_id("MRN-100001")
    text = r.get_entry("LAB-005")
    assert text is not None
    assert "KRAS" in text


def test_chart_retriever_has_entry():
    r = ChartRetriever.from_patient_id("MRN-100001")
    assert r.has_entry("LAB-005") is True
    assert r.has_entry("LAB-999") is False


def test_chart_retriever_from_patient_id_raises_when_missing():
    with pytest.raises(FileNotFoundError):
        ChartRetriever.from_patient_id("MRN-NOPE")
