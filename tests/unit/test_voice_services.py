"""Unit tests for cross-platform TTS, STT WAV decoding & 413 handling, /v1/voice/tts, and comparison retrieval."""

import io
import struct
import wave

import httpx
import pytest
from fastapi.testclient import TestClient

from services.api.deps import AppContainer
from services.api.embeddings.fake import FakeEmbeddingProvider
from services.api.retrieval.retriever import (
    InMemoryRetriever,
    RetrievedChunk,
    decompose_comparison_queries,
)
from services.stt.main import _decode_wav_to_float32
from services.tts.main import _clean_for_speech, _resolve_edge_voice, _silent_wav, _wav_has_audio
from shared.clients.stt import infer_audio_mime
from tests.conftest import FakeTtsClient


def _make_pcm_wav(samples: list[int], sample_rate: int = 16000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


@pytest.mark.unit
def test_tts_clean_for_speech_and_wav_detection() -> None:
    raw = (
        "### Year 3\n"
        "The **BSc AI** page is [here](https://www.nsbm.ac.lk/ai) "
        "([foc-prog-bsc-data-science-plymouth]) [doc_id] or https://nsbm.ac.lk."
    )
    cleaned = _clean_for_speech(raw)
    assert "**" not in cleaned
    assert "###" not in cleaned
    assert "[doc_id]" not in cleaned
    assert "foc-prog-" not in cleaned
    assert "()" not in cleaned
    assert "https://" not in cleaned
    assert "BSc AI" in cleaned

    # Silent WAV must be detected as non-audio
    assert _wav_has_audio(_silent_wav()) is False

    # Synthetic tone WAV must be detected as real audio
    tone_wav = _make_pcm_wav([8000, -8000] * 50)
    assert _wav_has_audio(tone_wav) is True

    # Neural voice resolution maps Piper names to default AvaNeural and preserves explicit Neural voices
    assert _resolve_edge_voice("en_US-amy-medium") == "en-US-AvaNeural"
    assert _resolve_edge_voice("en-GB-SoniaNeural") == "en-GB-SoniaNeural"


@pytest.mark.unit
def test_stt_native_wav_decoder_and_mime_inference() -> None:
    assert infer_audio_mime("query.wav") == "audio/wav"
    assert infer_audio_mime("query.webm") == "audio/webm"
    assert infer_audio_mime("clip.ogg") == "audio/ogg"
    assert infer_audio_mime("voice.m4a") == "audio/mp4"

    # 16 kHz mono WAV decodes directly without PyAV
    wav_16k = _make_pcm_wav([16384, -16384] * 800, sample_rate=16000, channels=1)
    arr_16k = _decode_wav_to_float32(wav_16k, target_sr=16000)
    assert arr_16k is not None
    assert len(arr_16k) == 1600
    assert abs(float(arr_16k[0]) - 0.5) < 0.01

    # 32 kHz stereo WAV downmixes to mono and resamples to 16 kHz
    wav_32k_stereo = _make_pcm_wav([16384, 16384] * 1600, sample_rate=32000, channels=2)
    arr_resampled = _decode_wav_to_float32(wav_32k_stereo, target_sr=16000)
    assert arr_resampled is not None
    assert len(arr_resampled) == 800

    # Non-WAV bytes cleanly return None so PyAV fallback can handle them
    assert _decode_wav_to_float32(b"\x1a\x45\xdf\xa3not-a-wav") is None


class _TooLargeSttClient:
    async def transcribe(self, audio_bytes: bytes, filename: str = "audio.wav", language: str | None = "en"):
        req = httpx.Request("POST", "http://127.0.0.1:8100/v1/stt")
        resp = httpx.Response(413, request=req, json={"detail": "Audio duration exceeds limit"})
        raise httpx.HTTPStatusError("413", request=req, response=resp)


@pytest.mark.unit
def test_voice_query_propagates_stt_413(client: TestClient, seeded_container: AppContainer) -> None:
    seeded_container.stt_client = _TooLargeSttClient()
    resp = client.post(
        "/v1/voice/query",
        files={"audio": ("long.webm", b"\x1a\x45\xdf\xa3" + b"\x00" * 32, "audio/webm")},
    )
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "audio_too_large"


@pytest.mark.unit
def test_voice_tts_endpoint_ok_and_unavailable(client: TestClient, seeded_container: AppContainer) -> None:
    seeded_container.tts_client = FakeTtsClient(fail=False)
    r_ok = client.post("/v1/voice/tts", json={"text": "Welcome to NSBM Faculty of Computing."})
    assert r_ok.status_code == 200
    assert r_ok.headers["content-type"].startswith("audio/wav")
    assert r_ok.content.startswith(b"RIFF")

    seeded_container.tts_client = FakeTtsClient(fail=True)
    r_down = client.post("/v1/voice/tts", json={"text": "Hello"})
    assert r_down.status_code == 503
    assert r_down.json()["error"]["code"] == "tts_unavailable"


@pytest.mark.unit
def test_comparison_query_decomposition_and_balanced_retrieval() -> None:
    assert decompose_comparison_queries("Compare Plymouth Data Science vs UGC Data Science") == [
        "Plymouth Data Science",
        "UGC Data Science",
    ]
    assert decompose_comparison_queries("Compare Plymouth and UGC Software Engineering") == [
        "Plymouth Software Engineering",
        "UGC Software Engineering",
    ]
    assert decompose_comparison_queries("Plymouth vs UGC Computer Networks?") == [
        "Plymouth Computer Networks",
        "UGC Computer Networks",
    ]
    assert decompose_comparison_queries("What modules are in Plymouth BSc Artificial Intelligence?") == [
        "What modules are in Plymouth BSc Artificial Intelligence?"
    ]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_in_memory_retriever_balances_plymouth_vs_ugc() -> None:
    emb = FakeEmbeddingProvider(dim=64)
    chunks = [
        RetrievedChunk(
            doc_id="foc-prog-bsc-data-science-plymouth",
            chunk_id=f"plym-{i}",
            title="BSc (Hons) Data Science (University of Plymouth, UK)",
            text=f"University of Plymouth UK 3-year UGC-recognized Data Science degree section {i}.",
            score=0.0,
        )
        for i in range(4)
    ] + [
        RetrievedChunk(
            doc_id="foc-prog-bsc-data-science-ugc",
            chunk_id=f"ugc-{i}",
            title="BSc (Honors) in Data Science (NSBM / UGC)",
            text=f"NSBM UGC approved 4-year local Data Science honours degree section {i}.",
            score=0.0,
        )
        for i in range(4)
    ]
    retriever = InMemoryRetriever(embedder=emb, chunks=chunks)
    res = await retriever.retrieve("Compare Plymouth Data Science vs UGC Data Science", top_k=6, score_threshold=0.0)
    doc_ids = [c.doc_id for c in res]
    assert doc_ids.count("foc-prog-bsc-data-science-plymouth") == 3
    assert doc_ids.count("foc-prog-bsc-data-science-ugc") == 3
