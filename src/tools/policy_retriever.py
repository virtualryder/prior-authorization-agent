"""
Policy retriever — Chroma corpus over payer medical policies.

Splits each .md policy into criterion-sized chunks (one chunk per criterion
heading) so similarity search returns the most-relevant criterion for a
query. The criteria-extractor LLM then converts the matched policy text into
structured `Criterion` records.

Implementation notes:
  - Uses the same Chroma default embedder (ONNX MiniLM) the 311 agent uses
    so the runtime stays offline-capable after the Docker pre-warm step.
  - Collection is in-memory by default (rebuilt from `data/policies/` on
    process start). For production, swap to a persistent Chroma cluster
    refreshed via the payer's policy library API.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import chromadb

from ..config import POLICIES_DIR


# ── Public types ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PolicyMatch:
    payer_id: str            # e.g. 'horizon_health_xelodix' (matches the filename stem)
    chunk_id: str
    text: str
    similarity: float        # 0..1; higher is better


# ── Implementation ───────────────────────────────────────────────────────────

# Split on H2/H3 boundaries — policies are markdown with `##` and `###`.
_HEADING_SPLIT = re.compile(r"^(#{2,3} .+?)$", re.MULTILINE)


def _split_policy(text: str) -> list[tuple[str, str]]:
    """
    Return [(chunk_label, chunk_text), ...] split at H2/H3 headings.
    The first chunk (preamble before any heading) is labeled 'preamble'.
    """
    parts = _HEADING_SPLIT.split(text)
    chunks: list[tuple[str, str]] = []
    if parts and parts[0].strip():
        chunks.append(("preamble", parts[0].strip()))
    for i in range(1, len(parts), 2):
        heading = parts[i].lstrip("#").strip()
        body = parts[i + 1].strip() if i + 1 < len(parts) else ""
        chunks.append((heading, f"{heading}\n\n{body}"))
    return chunks


class PolicyRetriever:
    """Chroma-backed retriever over the payer policy corpus."""

    def __init__(self, policies_dir: Path | None = None) -> None:
        self.policies_dir = policies_dir or POLICIES_DIR
        self._client = chromadb.EphemeralClient()
        self._collection = self._client.create_collection(
            name="payer_policies",
            metadata={"hnsw:space": "cosine"},
        )
        self._seed()

    def _seed(self) -> None:
        ids: list[str] = []
        docs: list[str] = []
        metas: list[dict] = []
        for path in sorted(self.policies_dir.glob("*.md")):
            payer_id = path.stem
            text = path.read_text(encoding="utf-8")
            for idx, (label, chunk) in enumerate(_split_policy(text)):
                chunk_id = f"{payer_id}::chunk-{idx:03d}"
                ids.append(chunk_id)
                docs.append(chunk)
                metas.append({"payer_id": payer_id, "label": label, "source_path": str(path)})
        if ids:
            self._collection.add(ids=ids, documents=docs, metadatas=metas)

    def load_full_policy(self, payer_id: str) -> Optional[str]:
        """Return the full markdown text of a policy, or None if not found."""
        path = self.policies_dir / f"{payer_id}.md"
        if not path.exists():
            return None
        return path.read_text(encoding="utf-8")

    def search(self, *, query: str, payer_id: str, top_k: int = 4) -> list[PolicyMatch]:
        """
        Search within a single payer's policy corpus. Returns the top-k
        matching criterion-sized chunks sorted by similarity (descending).
        """
        if not query.strip():
            return []
        result = self._collection.query(
            query_texts=[query],
            n_results=top_k,
            where={"payer_id": payer_id},
        )
        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        out: list[PolicyMatch] = []
        for cid, dist, doc in zip(ids, distances, documents):
            similarity = max(0.0, 1.0 - dist)
            out.append(PolicyMatch(payer_id=payer_id, chunk_id=cid, text=doc,
                                   similarity=round(similarity, 3)))
        return out
