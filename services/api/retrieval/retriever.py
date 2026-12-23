"""Retriever protocol, QdrantRetriever, and InMemoryRetriever."""

import math
import re
from dataclasses import dataclass
from typing import Any, Protocol

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from services.api.embeddings.provider import EmbeddingProvider
from shared.schemas import Citation

_MULTI_PATHWAY_RE = re.compile(
    r"\b(compare|difference\s+between|differences|vs\.?|versus|both|all\s+(?:degrees|programmes|programs)|"
    r"plymouth\s+and\s+ugc|ugc\s+and\s+plymouth|plymouth\s+and\s+vu|vu\s+and\s+plymouth)\b",
    re.I,
)


@dataclass(frozen=True)
class RetrievedChunk:
    doc_id: str
    chunk_id: str
    title: str
    text: str
    score: float
    source_url: str | None = None

    def to_citation(self) -> Citation:
        return Citation(
            doc_id=self.doc_id,
            title=self.title,
            source_url=self.source_url,
            chunk_id=self.chunk_id,
        )


def is_multi_pathway_query(query: str) -> bool:
    """Detect explicit comparison or multi-pathway queries that need balanced doc coverage."""
    if _MULTI_PATHWAY_RE.search(query):
        return True
    q_low = query.lower()
    partners = sum(
        1
        for pat in (r"\bplymouth\b", r"\bugc\b", r"\b(?:victoria\s+university|vu)\b")
        if re.search(pat, q_low)
    )
    return partners >= 2


def diversify_chunks(
    scored: list[RetrievedChunk],
    top_k: int = 6,
    max_per_doc: int = 3,
    score_margin: float = 0.05,
    force_diverse: bool = False,
) -> list[RetrievedChunk]:
    """Select up to top_k chunks while preventing one doc from starving close multi-pathway matches.

    - For explicit comparison/multi-pathway queries (force_diverse=True), caps each doc_id at
      max_per_doc so multiple pathways are represented cleanly.
    - For normal queries, applies max_per_doc only against secondary documents within score_margin
      of the top chunk, preserving single-programme depth while preventing ambiguous queries from
      missing sibling degrees.
    """
    if not scored:
        return []
    if max_per_doc <= 0 or max_per_doc >= top_k:
        return scored[:top_k]

    top_doc = scored[0].doc_id
    min_diverse_score = scored[0].score - score_margin
    selected: list[RetrievedChunk] = []
    counts: dict[str, int] = {}
    overflow: list[RetrievedChunk] = []

    for ch in scored:
        cnt = counts.get(ch.doc_id, 0)
        eligible = cnt < max_per_doc and (
            force_diverse or ch.doc_id == top_doc or ch.score >= min_diverse_score
        )
        if eligible:
            selected.append(ch)
            counts[ch.doc_id] = cnt + 1
            if len(selected) >= top_k:
                return selected
        else:
            overflow.append(ch)

    for ch in overflow:
        if len(selected) >= top_k:
            break
        selected.append(ch)
    return selected


class Retriever(Protocol):
    async def retrieve(
        self,
        query: str,
        top_k: int = 6,
        score_threshold: float = 0.35,
    ) -> list[RetrievedChunk]: ...

    async def ping(self) -> bool: ...


class QdrantRetriever:
    """Qdrant vector retriever filtering strictly on is_current=True."""

    def __init__(
        self,
        qdrant_url: str,
        collection_name: str,
        embedder: EmbeddingProvider,
        max_chunks_per_doc: int = 3,
    ) -> None:
        # Docker / remote Qdrant:
        # self._client = QdrantClient(url=qdrant_url, timeout=5.0, check_compatibility=False)
        if qdrant_url.startswith(("http://", "https://")):
            self._client = QdrantClient(url=qdrant_url, timeout=5, check_compatibility=False)
        else:
            self._client = QdrantClient(path=qdrant_url)
        self._collection = collection_name
        self._embedder = embedder
        self._max_chunks_per_doc = max_chunks_per_doc

    async def ping(self) -> bool:
        try:
            self._client.get_collections()
            return True
        except Exception:
            return False

    async def retrieve(
        self,
        query: str,
        top_k: int = 6,
        score_threshold: float = 0.35,
    ) -> list[RetrievedChunk]:
        vector = self._embedder.embed([query])[0]
        flt = qm.Filter(
            must=[
                qm.FieldCondition(
                    key="is_current",
                    match=qm.MatchValue(value=True),
                )
            ]
        )
        candidate_limit = max(top_k * 3, 18)
        res = self._client.query_points(
            collection_name=self._collection,
            query=vector,
            query_filter=flt,
            limit=candidate_limit,
            score_threshold=score_threshold,
            with_payload=True,
        )
        chunks: list[RetrievedChunk] = []
        for point in res.points:
            payload: dict[str, Any] = point.payload or {}
            chunks.append(
                RetrievedChunk(
                    doc_id=str(payload.get("doc_id", "")),
                    chunk_id=str(payload.get("chunk_id", point.id)),
                    title=str(payload.get("title", "")),
                    text=str(payload.get("text", "")),
                    score=float(point.score),
                    source_url=payload.get("source_url"),
                )
            )
        return diversify_chunks(
            chunks,
            top_k=top_k,
            max_per_doc=self._max_chunks_per_doc,
            force_diverse=is_multi_pathway_query(query),
        )


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class InMemoryRetriever:
    """In-memory retriever for unit/integration/eval tests."""

    def __init__(
        self,
        embedder: EmbeddingProvider,
        chunks: list[RetrievedChunk] | None = None,
        max_chunks_per_doc: int = 3,
    ) -> None:
        self._embedder = embedder
        self._items: list[tuple[RetrievedChunk, list[float]]] = []
        self._max_chunks_per_doc = max_chunks_per_doc
        self.healthy = True
        if chunks:
            self.add_chunks(chunks)

    def add_chunks(self, chunks: list[RetrievedChunk]) -> None:
        vectors = self._embedder.embed([f"{c.title}\n{c.text}" for c in chunks])
        for chunk, vec in zip(chunks, vectors, strict=True):
            self._items.append((chunk, vec))

    async def ping(self) -> bool:
        return self.healthy

    async def retrieve(
        self,
        query: str,
        top_k: int = 6,
        score_threshold: float = 0.35,
    ) -> list[RetrievedChunk]:
        if not self.healthy:
            raise ConnectionError("Simulated Qdrant outage")
        if not self._items:
            return []
        q_vec = self._embedder.embed([query])[0]
        scored: list[RetrievedChunk] = []
        for chunk, vec in self._items:
            sim = _cosine(q_vec, vec)
            if sim >= score_threshold:
                scored.append(
                    RetrievedChunk(
                        doc_id=chunk.doc_id,
                        chunk_id=chunk.chunk_id,
                        title=chunk.title,
                        text=chunk.text,
                        score=sim,
                        source_url=chunk.source_url,
                    )
                )
        scored.sort(key=lambda c: c.score, reverse=True)
        return diversify_chunks(
            scored[: max(top_k * 3, 18)],
            top_k=top_k,
            max_per_doc=self._max_chunks_per_doc,
            force_diverse=is_multi_pathway_query(query),
        )
