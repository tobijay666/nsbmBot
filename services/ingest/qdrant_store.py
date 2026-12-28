"""Qdrant knowledge store with payload indexes and safe versioning."""

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from services.ingest.chunker import DocumentChunk


class QdrantKnowledgeStore:
    """Manages Qdrant collection schema, versioned upserts, and document purges."""

    def __init__(self, qdrant_url: str, collection_name: str, embed_dim: int = 384) -> None:
        # Docker / remote Qdrant:
        # self._client = QdrantClient(url=qdrant_url, timeout=10.0, check_compatibility=False)
        if qdrant_url.startswith(("http://", "https://")):
            self._client = QdrantClient(url=qdrant_url, timeout=10, check_compatibility=False)
        else:
            self._client = QdrantClient(path=qdrant_url)
        self._collection = collection_name
        self._embed_dim = embed_dim

    def ensure_collection(self) -> None:
        existing = {c.name for c in self._client.get_collections().collections}
        if self._collection not in existing:
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=qm.VectorParams(size=self._embed_dim, distance=qm.Distance.COSINE),
            )
            for field_name, schema in [
                ("doc_id", qm.PayloadSchemaType.KEYWORD),
                ("chunk_id", qm.PayloadSchemaType.KEYWORD),
                ("chunk_index", qm.PayloadSchemaType.INTEGER),
                ("title", qm.PayloadSchemaType.KEYWORD),
                ("category", qm.PayloadSchemaType.KEYWORD),
                ("faculty", qm.PayloadSchemaType.KEYWORD),
                ("version", qm.PayloadSchemaType.INTEGER),
                ("effective_from", qm.PayloadSchemaType.KEYWORD),
                ("is_current", qm.PayloadSchemaType.BOOL),
            ]:
                self._client.create_payload_index(
                    collection_name=self._collection,
                    field_name=field_name,
                    field_schema=schema,
                )

    def upsert_versioned_chunks(
        self,
        doc_id: str,
        version: int,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
    ) -> int:
        """Upsert new version points, then mark prior versions is_current=False."""
        self.ensure_collection()
        points = [
            qm.PointStruct(
                id=chunk.point_id,
                vector=vec,
                payload={
                    "doc_id": chunk.doc_id,
                    "chunk_id": chunk.chunk_id,
                    "chunk_index": chunk.chunk_index,
                    "title": chunk.title,
                    "category": chunk.category,
                    "faculty": chunk.faculty,
                    "source_url": chunk.source_url,
                    "approved_by": chunk.approved_by,
                    "approved_on": chunk.approved_on,
                    "version": chunk.version,
                    "effective_from": chunk.effective_from,
                    "is_current": True,
                    "text": chunk.text,
                },
            )
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        self._client.upsert(collection_name=self._collection, points=points)

        # Mark prior versions of this doc_id as non-current
        self._client.set_payload(
            collection_name=self._collection,
            payload={"is_current": False},
            points=qm.FilterSelector(
                filter=qm.Filter(
                    must=[
                        qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id)),
                    ],
                    must_not=[
                        qm.FieldCondition(key="version", match=qm.MatchValue(value=version)),
                    ],
                )
            ),
        )
        # Also retire stale trailing chunks on same-version re-ingests (e.g. shortened docs)
        current_chunk_ids = [chunk.chunk_id for chunk in chunks]
        if current_chunk_ids:
            self._client.set_payload(
                collection_name=self._collection,
                payload={"is_current": False},
                points=qm.FilterSelector(
                    filter=qm.Filter(
                        must=[
                            qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id)),
                            qm.FieldCondition(key="version", match=qm.MatchValue(value=version)),
                        ],
                        must_not=[
                            qm.FieldCondition(
                                key="chunk_id",
                                match=qm.MatchAny(any=current_chunk_ids),
                            ),
                        ],
                    )
                ),
            )
        return len(points)

    def purge_doc(self, doc_id: str) -> int:
        """Delete all points for doc_id and return approximate deleted count."""
        self.ensure_collection()
        flt = qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))])
        count_res = self._client.count(collection_name=self._collection, count_filter=flt, exact=True)
        self._client.delete(
            collection_name=self._collection,
            points_selector=qm.FilterSelector(filter=flt),
        )
        return int(count_res.count)
