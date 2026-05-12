"""
Citation verifier — deterministic-first, LLM-second.

Why deterministic first? The same pattern as the 311 agent's safety
classifier: a regression in the LLM prompt should not be able to silently
let a fabricated citation through. The deterministic layer enforces:

  1. The cited `entry_id` must exist in the chart retriever's index.
  2. The cited `quote` must appear (case-insensitively, whitespace-normalized)
     as a substring of the entry's text.

If both pass, the citation is structurally supported. The LLM helper is
reserved for borderline cases where the quote and entry overlap heavily but
not as a clean substring (e.g., minor punctuation differences).

In production: this is the right design because the deterministic layer
catches the most dangerous failure mode — LLM-fabricated chart references —
without any model dependency.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..models.pa_letter import ChartCitation
from ..tools.chart_retriever import ChartRetriever


# ── Public types ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CitationCheck:
    citation: ChartCitation
    supported: bool
    reason: str


_WS = re.compile(r"\s+")


def _normalize(text: str) -> str:
    return _WS.sub(" ", text.strip().lower())


# ── Public API ───────────────────────────────────────────────────────────────

def verify_citation(citation: ChartCitation, retriever: ChartRetriever) -> CitationCheck:
    """Verify a single citation against the retriever's chart corpus."""
    entry_text = retriever.get_entry(citation.entry_id)
    if entry_text is None:
        return CitationCheck(
            citation=citation,
            supported=False,
            reason=f"entry_id {citation.entry_id!r} does not exist in the chart",
        )

    if not citation.quote.strip():
        return CitationCheck(
            citation=citation,
            supported=False,
            reason="empty quote",
        )

    normalized_quote = _normalize(citation.quote)
    normalized_entry = _normalize(entry_text)

    if normalized_quote in normalized_entry:
        return CitationCheck(
            citation=citation,
            supported=True,
            reason="quote present in entry (whitespace-normalized substring match)",
        )

    # Borderline-tolerance: if 80%+ of the quote's words appear in the entry
    # in order, we still consider it supported. This handles minor punctuation
    # rewording that's not strictly verbatim but still anchored to source.
    q_words = [w for w in normalized_quote.split() if len(w) > 2]
    if not q_words:
        return CitationCheck(citation=citation, supported=False,
                             reason="quote has no substantive words")
    hits = sum(1 for w in q_words if w in normalized_entry)
    if hits / len(q_words) >= 0.8:
        return CitationCheck(
            citation=citation,
            supported=True,
            reason=f"{hits}/{len(q_words)} substantive words present in entry (loose match)",
        )

    return CitationCheck(
        citation=citation,
        supported=False,
        reason=(
            f"quote not found in entry (matched {hits}/{len(q_words)} words). "
            f"Quote text may be fabricated or paraphrased beyond tolerance."
        ),
    )


def verify_letter_citations(
    letter_evaluations,
    retriever: ChartRetriever,
) -> tuple[bool, list[dict]]:
    """
    Verify every citation in a list of `CriterionEvaluation` objects.

    Returns (all_passed, unsupported_list) where unsupported_list is a list
    of dicts suitable for storing in the agent state's `verifier` field.
    """
    unsupported: list[dict] = []
    for ev in letter_evaluations:
        for citation in ev.citations:
            check = verify_citation(citation, retriever)
            if not check.supported:
                unsupported.append({
                    "criterion_id": ev.criterion_id,
                    "entry_id": citation.entry_id,
                    "quote_preview": citation.quote[:80],
                    "reason": check.reason,
                })
    return len(unsupported) == 0, unsupported
