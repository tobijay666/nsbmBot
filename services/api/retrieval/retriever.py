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
_VS_SPLIT_RE = re.compile(r"\b(?:vs\.?|versus)\b", re.I)
_COMPARE_LEAD_RE = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+|tell\s+me\s+)?"
    r"(?:what\s+(?:is|are)\s+the\s+)?(?:differences?\s+between|compare)\s+",
    re.I,
)
_COMPARE_AND_RE = re.compile(
    r"(?:differences?\s+between|compare)\s+(.+?)\s+and\s+(.+)",
    re.I,
)
_PATHWAY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("plymouth", re.compile(r"\b(?:university\s+of\s+)?plymouth(?:\s*\(?uk\)?)?\b", re.I)),
    ("ugc", re.compile(r"\b(?:nsbm\s*/\s*)?ugc(?:\s+approved)?\b", re.I)),
    ("vu", re.compile(r"\b(?:victoria\s+university(?:\s*\(?australia\)?)?|vu)\b", re.I)),
)
_PATHWAY_BOOST = 0.04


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


def _matched_pathways(text: str) -> list[str]:
    return [name for name, pat in _PATHWAY_PATTERNS if pat.search(text)]


def _strip_pathways(text: str) -> str:
    cleaned = text
    for _, pat in _PATHWAY_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    cleaned = re.sub(r"\b(?:the|a|an|degree|degrees|programme|programmes|program|programs|course|courses|at|nsbm|in|of|for)\b", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"[^a-zA-Z0-9\s]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _clean_subquery(part: str) -> str:
    cleaned = part.strip(" \t\r\n?!.,;:-")
    cleaned = re.sub(r"^(?:the|both)\s+", "", cleaned, flags=re.I)
    return re.sub(r"\s+", " ", cleaned).strip()


def _propagate_shared_subject(sides: list[str]) -> list[str]:
    """Turn ['Plymouth', 'UGC Data Science'] into ['Plymouth Data Science', 'UGC Data Science']."""
    subjects = [_strip_pathways(s) for s in sides]
    non_empty_subjects = [subj for subj in subjects if len(subj) >= 2]
    if not non_empty_subjects:
        return sides
    shared = non_empty_subjects[-1]
    result: list[str] = []
    for side, subj in zip(sides, subjects, strict=True):
        if not subj and _matched_pathways(side):
            result.append(f"{side} {shared}".strip())
        else:
            result.append(side)
    return result


def decompose_comparison_queries(query: str) -> list[str]:
    """Split explicit comparison/multi-pathway queries into focused per-side sub-queries."""
    raw = query.strip().rstrip("?!.")
    if not raw:
        return [query]

    sides: list[str] = []
    if _VS_SPLIT_RE.search(raw):
        body = _COMPARE_LEAD_RE.sub("", raw).strip()
        sides = [_clean_subquery(p) for p in _VS_SPLIT_RE.split(body) if _clean_subquery(p)]
    else:
        m = _COMPARE_AND_RE.search(raw)
        if m:
            sides = [_clean_subquery(m.group(1)), _clean_subquery(m.group(2))]

    if len(sides) >= 2:
        sides = _propagate_shared_subject(sides)
    else:
        pathways = _matched_pathways(raw)
        if len(pathways) >= 2:
            body = _COMPARE_LEAD_RE.sub("", raw).strip()
            built: list[str] = []
            for target in pathways:
                sub = body
                for other, pat in _PATHWAY_PATTERNS:
                    if other != target:
                        sub = pat.sub(" ", sub)
                sub = re.sub(r"\b(?:vs\.?|versus|and|or|both|compare|between)\b", " ", sub, flags=re.I)
                sub = _clean_subquery(sub)
                if sub:
                    built.append(sub)
            sides = built

    unique: list[str] = []
    seen: set[str] = set()
    for s in sides:
        key = s.lower()
        if len(key) >= 2 and key not in seen:
            seen.add(key)
            unique.append(s)
    return unique if len(unique) >= 2 else [query]


def _rerank_for_single_pathway(query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Prefer matching awarding-body docs when a query explicitly names one pathway."""
    pathways = _matched_pathways(query)
    if len(pathways) != 1 or not chunks:
        return chunks
    suffix = f"-{pathways[0]}"
    return sorted(
        chunks,
        key=lambda c: (c.score + (_PATHWAY_BOOST if c.doc_id.endswith(suffix) else 0.0), c.score),
        reverse=True,
    )


def _merge_subquery_results(
    per_query_chunks: list[list[RetrievedChunk]],
    top_k: int = 6,
    max_per_doc: int = 3,
) -> list[RetrievedChunk]:
    """Round-robin merge per-side retrieval lists so every comparison side is represented."""
    if not per_query_chunks:
        return []
    per_doc_cap = min(max_per_doc, max(2, top_k // max(1, len(per_query_chunks))))
    selected: list[RetrievedChunk] = []
    seen_chunks: set[str] = set()
    doc_counts: dict[str, int] = {}
    cursors = [0] * len(per_query_chunks)

    while len(selected) < top_k:
        progressed = False
        for idx, bucket in enumerate(per_query_chunks):
            while cursors[idx] < len(bucket):
                ch = bucket[cursors[idx]]
                cursors[idx] += 1
                if ch.chunk_id in seen_chunks:
                    continue
                if doc_counts.get(ch.doc_id, 0) >= per_doc_cap:
                    continue
                selected.append(ch)
                seen_chunks.add(ch.chunk_id)
                doc_counts[ch.doc_id] = doc_counts.get(ch.doc_id, 0) + 1
                progressed = True
                break
            if len(selected) >= top_k:
                break
        if not progressed:
            break

    if len(selected) < top_k:
        for bucket in per_query_chunks:
            for ch in bucket:
                if len(selected) >= top_k:
                    break
                if ch.chunk_id in seen_chunks:
                    continue
                if doc_counts.get(ch.doc_id, 0) >= max_per_doc:
                    continue
                selected.append(ch)
                seen_chunks.add(ch.chunk_id)
                doc_counts[ch.doc_id] = doc_counts.get(ch.doc_id, 0) + 1

    return selected


def is_multi_pathway_query(query: str) -> bool:
    """Detect explicit comparison or multi-pathway queries that need balanced doc coverage."""
    if _MULTI_PATHWAY_RE.search(query):
        return True
    return len(_matched_pathways(query)) >= 2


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

    def _query_vector(
        self,
        vector: list[float],
        limit: int,
        score_threshold: float,
    ) -> list[RetrievedChunk]:
        flt = qm.Filter(
            must=[
                qm.FieldCondition(
                    key="is_current",
                    match=qm.MatchValue(value=True),
                )
            ]
        )
        res = self._client.query_points(
            collection_name=self._collection,
            query=vector,
            query_filter=flt,
            limit=limit,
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
        return chunks

    async def retrieve(
        self,
        query: str,
        top_k: int = 6,
        score_threshold: float = 0.35,
    ) -> list[RetrievedChunk]:
        sub_queries = decompose_comparison_queries(query)
        vectors = self._embedder.embed(sub_queries)

        if len(sub_queries) >= 2:
            per_side_limit = max(top_k * 2, 12)
            per_query_chunks = [
                _rerank_for_single_pathway(
                    sq,
                    self._query_vector(vec, limit=per_side_limit, score_threshold=score_threshold),
                )
                for sq, vec in zip(sub_queries, vectors, strict=True)
            ]
            return _merge_subquery_results(
                per_query_chunks,
                top_k=top_k,
                max_per_doc=self._max_chunks_per_doc,
            )

        candidate_limit = max(top_k * 3, 18)
        chunks = _rerank_for_single_pathway(
            query,
            self._query_vector(vectors[0], limit=candidate_limit, score_threshold=score_threshold),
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

    def _score_vector(
        self,
        q_vec: list[float],
        limit: int,
        score_threshold: float,
    ) -> list[RetrievedChunk]:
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
        return scored[:limit]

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

        sub_queries = decompose_comparison_queries(query)
        vectors = self._embedder.embed(sub_queries)

        if len(sub_queries) >= 2:
            per_side_limit = max(top_k * 2, 12)
            per_query_chunks = [
                _rerank_for_single_pathway(
                    sq,
                    self._score_vector(vec, limit=per_side_limit, score_threshold=score_threshold),
                )
                for sq, vec in zip(sub_queries, vectors, strict=True)
            ]
            return _merge_subquery_results(
                per_query_chunks,
                top_k=top_k,
                max_per_doc=self._max_chunks_per_doc,
            )

        candidate_limit = max(top_k * 3, 18)
        scored = _rerank_for_single_pathway(
            query,
            self._score_vector(vectors[0], limit=candidate_limit, score_threshold=score_threshold),
        )
        return diversify_chunks(
            scored,
            top_k=top_k,
            max_per_doc=self._max_chunks_per_doc,
            force_diverse=is_multi_pathway_query(query),
        )
