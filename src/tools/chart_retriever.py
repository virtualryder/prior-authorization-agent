"""
Chart retriever — Chroma corpus over a SINGLE patient's clinical entries.

Unlike the policy retriever (which spans all payers), each chart retriever is
scoped to one patient. This matches the real PA workflow: the agent is acting
on behalf of one patient at a time, and there's no cross-patient retrieval
ever — that would be a HIPAA minimum-necessary violation.

The retriever flattens the patient chart via `PatientChart.all_entries()` and
indexes one entry per chunk so similarity search returns the most-relevant
chart entry (with its `entry_id`) for a criterion-shaped query. The citation
verifier later confirms every cited `entry_id` resolves to a real entry.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import chromadb

from ..config import PATIENTS_DIR
from ..models.chart import PatientChart


# ── Public types ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ChartMatch:
    entry_id: str
    kind: str                # 'condition' | 'lab' | 'medication' | etc.
    text: str
    similarity: float


# ── Implementation ───────────────────────────────────────────────────────────

class ChartRetriever:
    """One-patient-scoped Chroma retriever."""

    def __init__(self, chart: PatientChart) -> None:
        self.chart = chart
        self._client = chromadb.EphemeralClient()
        # Use a unique collection name per patient to keep them isolated
        # even if multiple retrievers exist in the same process.
        self._collection = self._client.create_collection(
            name=f"chart_{chart.patient.patient_id.replace('-','_').lower()}_{uuid.uuid4().hex[:6]}",
            metadata={"hnsw:space": "cosine"},
        )
        self._seed()

    @classmethod
    def from_file(cls, path: Path) -> "ChartRetriever":
        """Build a retriever from a JSON chart on disk."""
        data = json.loads(path.read_text(encoding="utf-8"))
        # Strip the leading underscore comment field if present.
        data.pop("_comment", None)
        chart = PatientChart(**data)
        return cls(chart)

    @classmethod
    def from_patient_id(cls, patient_id: str, patients_dir: Path | None = None) -> "ChartRetriever":
        """Find the JSON file for a patient_id under `data/patients/`."""
        directory = patients_dir or PATIENTS_DIR
        for path in directory.glob("*.json"):
            try:
                first_data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if first_data.get("patient", {}).get("patient_id") == patient_id:
                return cls.from_file(path)
        raise FileNotFoundError(f"No chart found for patient {patient_id}")

    def _seed(self) -> None:
        entries = self.chart.all_entries()
        if not entries:
            return
        self._collection.add(
            ids=[e[0] for e in entries],
            documents=[e[2] for e in entries],
            metadatas=[{"entry_id": e[0], "kind": e[1]} for e in entries],
        )

    def search(self, *, query: str, top_k: int = 5) -> list[ChartMatch]:
        if not query.strip():
            return []
        result = self._collection.query(query_texts=[query], n_results=top_k)
        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        out: list[ChartMatch] = []
        for cid, dist, doc, meta in zip(ids, distances, documents, metadatas):
            similarity = max(0.0, 1.0 - dist)
            out.append(ChartMatch(
                entry_id=cid,
                kind=meta.get("kind", "unknown"),
                text=doc,
                similarity=round(similarity, 3),
            ))
        return out

    def get_entry(self, entry_id: str) -> Optional[str]:
        """Return the raw text of a specific entry by ID. Used by the citation verifier."""
        result = self._collection.get(ids=[entry_id])
        docs = result.get("documents") or []
        return docs[0] if docs else None

    def has_entry(self, entry_id: str) -> bool:
        return self.get_entry(entry_id) is not None
