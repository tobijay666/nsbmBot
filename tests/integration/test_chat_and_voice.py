"""Integration tests for /v1/chat, /v1/voice/query, and failure degradation."""

import pytest
from fastapi.testclient import TestClient

from prompts.templates import (
    ACK_OUT_OF_SCOPE_TEMPLATE,
    CLARIFY_AUDIO_TEMPLATE,
    DEGRADED_TEMPLATE,
    NO_EVIDENCE_TEMPLATE,
)
from services.api.deps import AppContainer
from services.api.llm.fake import FakeLLMProvider
from services.api.retrieval.retriever import InMemoryRetriever
from tests.conftest import FakeSttClient, FakeTtsClient


@pytest.mark.integration
def test_chat_in_scope_and_out_of_scope(client: TestClient, seeded_container: AppContainer) -> None:
    # In-scope grounded answer
    r1 = client.post("/v1/chat", json={"message": "What modules are in BSc Software Engineering?"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["guardrail"]["intent"] == "in_scope"
    assert d1["guardrail"]["action"] == "answer"
    assert len(d1["citations"]) >= 1
    assert d1["degraded"] is False

    # Out-of-scope: deterministic template, 0 LLM calls
    assert isinstance(seeded_container.llm, FakeLLMProvider)
    calls_before = len(seeded_container.llm.calls)
    r2 = client.post("/v1/chat", json={"message": "Who will win the next election?"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["reply"] == ACK_OUT_OF_SCOPE_TEMPLATE
    assert d2["guardrail"]["intent"] == "out_of_scope"
    assert len(seeded_container.llm.calls) == calls_before


@pytest.mark.integration
def test_degradation_matrix_qdrant_and_llm_down(client: TestClient, seeded_container: AppContainer) -> None:
    assert isinstance(seeded_container.retriever, InMemoryRetriever)
    seeded_container.retriever.healthy = False
    r_qdrant = client.post("/v1/chat", json={"message": "Tell me about BSc Software Engineering"})
    assert r_qdrant.status_code == 200
    assert r_qdrant.json()["degraded"] is True
    assert r_qdrant.json()["reply"] == NO_EVIDENCE_TEMPLATE

    seeded_container.retriever.healthy = True
    seeded_container.llm = FakeLLMProvider(should_fail=True)
    seeded_container.router._llm = seeded_container.llm
    r_llm = client.post("/v1/chat", json={"message": "Tell me about BSc Software Engineering"})
    assert r_llm.status_code == 200
    assert r_llm.json()["degraded"] is True
    assert r_llm.json()["reply"] == DEGRADED_TEMPLATE


@pytest.mark.integration
def test_voice_query_happy_path_and_failures(client: TestClient, seeded_container: AppContainer) -> None:
    # Happy path
    r_ok = client.post(
        "/v1/voice/query",
        files={"audio": ("q.wav", b"RIFF\x24\x00\x00\x00WAVEfmt ", "audio/wav")},
    )
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["transcript"]
    assert data["audio_b64"] is not None
    assert data["tts_error"] is None

    # Silent/short audio -> clarify
    seeded_container.stt_client = FakeSttClient(transcript=" ")
    r_silent = client.post(
        "/v1/voice/query",
        files={"audio": ("q.wav", b"RIFF", "audio/wav")},
    )
    assert r_silent.status_code == 200
    assert r_silent.json()["guardrail"]["action"] == "clarify"
    assert r_silent.json()["reply"] == CLARIFY_AUDIO_TEMPLATE

    # TTS down -> reply returned with audio_b64=None and tts_error
    seeded_container.stt_client = FakeSttClient()
    seeded_container.tts_client = FakeTtsClient(fail=True)
    r_tts_down = client.post(
        "/v1/voice/query",
        files={"audio": ("q.wav", b"RIFF", "audio/wav")},
    )
    assert r_tts_down.status_code == 200
    assert r_tts_down.json()["audio_b64"] is None
    assert r_tts_down.json()["tts_error"] == "tts_unavailable"

    # STT down -> 503 stt_unavailable
    seeded_container.stt_client = FakeSttClient(fail=True)
    r_stt_down = client.post(
        "/v1/voice/query",
        files={"audio": ("q.wav", b"RIFF", "audio/wav")},
    )
    assert r_stt_down.status_code == 503
    assert r_stt_down.json()["error"]["code"] == "stt_unavailable"
