"""Unit tests for replay auto-seeding, proxy rate limiting, session cleanup, purge errors, and Qdrant versioning."""

import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from services.api.deps import AppContainer, build_container
from services.api.main import create_app
from services.api.ratelimit import RateLimiter, get_client_ip
from services.api.retrieval.retriever import InMemoryRetriever
from services.api.sessions.memory_store import InMemorySessionStore
from services.api.sessions.store import Turn
from services.ingest.chunker import DocumentChunk
from services.ingest.qdrant_store import QdrantKnowledgeStore
from shared.settings import Settings


@pytest.mark.unit
@pytest.mark.asyncio
async def test_replay_mode_auto_seeds_corpus() -> None:
    cfg = Settings(app_env="dev", llm_mode="replay")
    container = build_container(cfg)
    assert isinstance(container.retriever, InMemoryRetriever)
    chunks = await container.retriever.retrieve("BSc Software Engineering NSBM", top_k=4, score_threshold=0.05)
    assert len(chunks) >= 1

    for q in (
        "Tell me about BSc Software Engineering at NSBM",
        "Where is NSBM located and what is the admissions hotline?",
    ):
        res = await container.router.handle_chat(q, session_id="s-replay")
        assert res.guardrail.intent == "in_scope"
        assert len(res.citations) >= 1


@pytest.mark.unit
def test_proxy_client_ip_and_rate_limiter_pruning() -> None:
    req_real = SimpleNamespace(headers={"x-real-ip": "203.0.113.10"}, client=SimpleNamespace(host="172.18.0.5"))
    req_fwd = SimpleNamespace(
        headers={"x-forwarded-for": "198.51.100.4, 172.18.0.5"},
        client=SimpleNamespace(host="172.18.0.5"),
    )
    req_direct = SimpleNamespace(headers={}, client=SimpleNamespace(host="127.0.0.1"))

    assert get_client_ip(req_real) == "203.0.113.10"  # type: ignore[arg-type]
    assert get_client_ip(req_fwd) == "198.51.100.4"  # type: ignore[arg-type]
    assert get_client_ip(req_direct) == "127.0.0.1"  # type: ignore[arg-type]

    limiter = RateLimiter(limit_per_min=1, prune_interval=2)
    assert limiter.check("ip-a")[0] is True
    assert limiter.check("ip-a")[0] is False
    # Different visitor behind same Nginx proxy has an independent bucket
    assert limiter.check("ip-b")[0] is True


@pytest.mark.unit
def test_chat_rate_limit_honors_x_real_ip(seeded_container: AppContainer) -> None:
    seeded_container.rate_limiter = RateLimiter(limit_per_min=1)
    app = create_app(settings=seeded_container.settings, container=seeded_container)
    client = TestClient(app)

    r1 = client.post("/v1/chat", json={"message": "Who won the election?"}, headers={"X-Real-IP": "10.0.0.1"})
    r2 = client.post("/v1/chat", json={"message": "Who won the election?"}, headers={"X-Real-IP": "10.0.0.1"})
    r3 = client.post("/v1/chat", json={"message": "Who won the election?"}, headers={"X-Real-IP": "10.0.0.2"})

    assert r1.status_code == 200
    assert r2.status_code == 429
    assert r3.status_code == 200


@pytest.mark.unit
def test_purge_document_returns_structured_503_when_qdrant_unavailable(
    client: TestClient,
    seeded_container: AppContainer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(self: Any, doc_id: str) -> int:
        raise ConnectionError("Qdrant offline")

    monkeypatch.setattr(QdrantKnowledgeStore, "purge_doc", _boom)
    resp = client.delete(
        "/v1/documents/foc-prog-bsc-software-engineering",
        headers={"X-Admin-Key": seeded_container.settings.admin_api_key},
    )
    assert resp.status_code == 503
    body = resp.json()
    assert body["error"]["code"] == "qdrant_unavailable"
    assert "request_id" in body["error"]


@pytest.mark.unit
def test_ready_reports_degraded_when_voice_services_down(seeded_container: AppContainer) -> None:
    seeded_container.settings = seeded_container.settings.model_copy(
        update={"stt_url": "http://127.0.0.1:1", "tts_url": "http://127.0.0.1:1"}
    )
    app = create_app(settings=seeded_container.settings, container=seeded_container)
    client = TestClient(app)
    resp = client.get("/v1/ready")
    assert resp.status_code == 200
    data = resp.json()
    assert data["checks"]["qdrant"] is True
    assert data["checks"]["stt"] is False
    assert data["checks"]["tts"] is False
    assert data["status"] == "degraded"


@pytest.mark.unit
def test_session_store_drops_orphan_assistant_turn_after_trim() -> None:
    store = InMemorySessionStore(ttl_seconds=60, max_turns=3, token_budget=1200)
    store.append("s1", Turn(role="user", content="Q1"))
    store.append("s1", Turn(role="assistant", content="A1"))
    store.append("s1", Turn(role="user", content="Q2"))
    store.append("s1", Turn(role="assistant", content="A2"))

    turns = store.get("s1")
    assert len(turns) == 2
    assert turns[0].role == "user"
    assert turns[0].content == "Q2"
    assert turns[1].role == "assistant"


@pytest.mark.unit
def test_qdrant_same_version_reingest_retires_stale_trailing_chunks(tmp_path: Path) -> None:
    store = QdrantKnowledgeStore(qdrant_url=str(tmp_path / "qdrant"), collection_name="test_kb", embed_dim=4)

    def _make_chunks(count: int) -> list[DocumentChunk]:
        return [
            DocumentChunk(
                point_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"foc-test-doc:v1:{i}")),
                doc_id="foc-test-doc",
                chunk_id=f"foc-test-doc:v1:{i}",
                chunk_index=i,
                title="Test Doc",
                category="programme",
                faculty="computing",
                source_url="https://nsbm.ac.lk/test",
                approved_by="qa",
                approved_on="2026-12-28",
                version=1,
                effective_from="2026-12-28",
                is_current=True,
                text=f"Paragraph {i}",
            )
            for i in range(count)
        ]

    # First ingest v1 with 4 chunks
    c4 = _make_chunks(4)
    store.upsert_versioned_chunks("foc-test-doc", 1, c4, [[0.1, 0.2, 0.3, 0.4]] * 4)

    # Re-ingest same version v1 shortened to 2 chunks
    c2 = _make_chunks(2)
    store.upsert_versioned_chunks("foc-test-doc", 1, c2, [[0.1, 0.2, 0.3, 0.4]] * 2)

    pts, _ = store._client.scroll(collection_name="test_kb", limit=20, with_payload=True)
    current_ids = sorted(p.payload["chunk_id"] for p in pts if p.payload and p.payload.get("is_current"))
    stale_ids = sorted(p.payload["chunk_id"] for p in pts if p.payload and not p.payload.get("is_current"))
    assert current_ids == ["foc-test-doc:v1:0", "foc-test-doc:v1:1"]
    assert stale_ids == ["foc-test-doc:v1:2", "foc-test-doc:v1:3"]
