"""Dependency container and FastAPI app state helpers."""

import logging
from dataclasses import dataclass
from pathlib import Path

from services.api.embeddings.fake import FakeEmbeddingProvider
from services.api.embeddings.fastembed_provider import FastEmbedProvider
from services.api.embeddings.provider import EmbeddingProvider
from services.api.guardrails.classifier import TopicClassifier
from services.api.guardrails.router import GuardrailRouter
from services.api.llm.fake import FakeLLMProvider
from services.api.llm.openrouter import OpenRouterProvider
from services.api.llm.provider import LLMProvider
from services.api.ratelimit import RateLimiter
from services.api.retrieval.retriever import (
    InMemoryRetriever,
    QdrantRetriever,
    RetrievedChunk,
    Retriever,
)
from services.api.sessions.memory_store import InMemorySessionStore
from services.api.sessions.store import SessionStore
from services.ingest.chunker import chunk_document
from services.ingest.loader import load_corpus
from shared.clients.stt import HttpSttClient, SttClient
from shared.clients.tts import HttpTtsClient, TtsClient
from shared.settings import Settings

logger = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class AppContainer:
    settings: Settings
    embedder: EmbeddingProvider
    retriever: Retriever
    llm: LLMProvider
    sessions: SessionStore
    router: GuardrailRouter
    rate_limiter: RateLimiter
    stt_client: SttClient
    tts_client: TtsClient


def seed_in_memory_retriever(
    retriever: InMemoryRetriever,
    manifest_path: Path | None = None,
    docs_dir: Path | None = None,
) -> int:
    """Seed an InMemoryRetriever from the checked-in corpus for replay/local demo mode."""
    manifest = manifest_path or (_REPO_ROOT / "corpus" / "manifest.yaml")
    docs = docs_dir or (_REPO_ROOT / "corpus" / "docs")
    if not manifest.is_file() or not docs.is_dir():
        logger.warning(
            "Replay corpus seeding skipped: manifest (%s) or docs dir (%s) not found.",
            manifest,
            docs,
        )
        return 0

    loaded_docs = load_corpus(str(manifest), str(docs))
    chunks: list[RetrievedChunk] = []
    for doc in loaded_docs:
        for ch in chunk_document(doc):
            chunks.append(
                RetrievedChunk(
                    doc_id=ch.doc_id,
                    chunk_id=ch.chunk_id,
                    title=ch.title,
                    text=ch.text,
                    score=1.0,
                    source_url=ch.source_url,
                )
            )
    if chunks:
        retriever.add_chunks(chunks)
    logger.info(
        "Seeded InMemoryRetriever in replay mode with %d chunks across %d documents.",
        len(chunks),
        len(loaded_docs),
    )
    return len(chunks)


def build_container(settings: Settings) -> AppContainer:
    """Wire production or replay/test adapters based on settings."""
    if settings.app_env == "test" or settings.llm_mode == "replay":
        embedder: EmbeddingProvider = FakeEmbeddingProvider(dim=settings.embed_dim)
        mem_retriever = InMemoryRetriever(embedder=embedder)
        if settings.app_env != "test":
            seed_in_memory_retriever(mem_retriever)
        retriever: Retriever = mem_retriever
        llm: LLMProvider = FakeLLMProvider()
    else:
        embedder = FastEmbedProvider(model_name=settings.embed_model, dim=settings.embed_dim)
        retriever = QdrantRetriever(
            qdrant_url=settings.qdrant_url,
            collection_name=settings.qdrant_collection,
            embedder=embedder,
        )
        llm = (
            OpenRouterProvider(
                api_key=settings.openrouter_api_key,
                base_url=settings.openrouter_base_url,
                model=settings.llm_model,
                timeout_s=settings.llm_timeout_s,
                max_retries=settings.llm_max_retries,
            )
            if settings.openrouter_api_key
            else FakeLLMProvider()
        )

    sessions: SessionStore = InMemorySessionStore(
        ttl_seconds=settings.session_ttl_seconds,
        max_turns=settings.session_max_turns,
        token_budget=settings.session_token_budget,
    )
    classifier = TopicClassifier(
        embedder=embedder,
        out_of_scope_threshold=settings.topic_gate_threshold,
    )
    score_threshold = (
        min(settings.retrieval_score_threshold, 0.15)
        if isinstance(embedder, FakeEmbeddingProvider)
        else settings.retrieval_score_threshold
    )
    router = GuardrailRouter(
        classifier=classifier,
        retriever=retriever,
        llm=llm,
        sessions=sessions,
        top_k=settings.retrieval_top_k,
        score_threshold=score_threshold,
    )
    return AppContainer(
        settings=settings,
        embedder=embedder,
        retriever=retriever,
        llm=llm,
        sessions=sessions,
        router=router,
        rate_limiter=RateLimiter(limit_per_min=settings.rate_limit_per_min),
        stt_client=HttpSttClient(settings.stt_url, settings.internal_api_key),
        tts_client=HttpTtsClient(settings.tts_url, settings.internal_api_key),
    )
