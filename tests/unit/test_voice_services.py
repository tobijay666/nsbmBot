"""Unit tests for cross-platform TTS, STT MIME/413 handling, and speech cleanup."""

import io
import struct
import wave

import httpx
import pytest
from fastapi.testclient import TestClient

from services.api.deps import AppContainer
from services.tts.main import _clean_for_speech, _silent_wav, _wav_has_audio
from shared.clients.stt import infer_audio_mime


@pytest.mark.unit
def test_tts_clean_for_speech_and_wav_detection() -> None:
    raw = "### Year 3\nThe **BSc AI** page is [here](https://www.nsbm.ac.lk/ai) [doc_id] or https://nsbm.ac.lk."
    cleaned = _clean_for_speech(raw)
    assert "**" not in cleaned
    assert "###" not in cleaned
    assert "[doc_id]" not in cleaned
    assert "https://" not in cleaned
    assert "BSc AI" in cleaned

    # Silent WAV must be detected as non-audio
    assert _wav_has_audio(_silent_wav()) is False

    # Synthetic tone WAV must be detected as real audio
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<100h", *([8000, -8000] * 50)))
    assert _wav_has_audio(buf.getvalue()) is True


@pytest.mark.unit
def test_stt_mime_inference() -> None:
    assert infer_audio_mime("query.wav") == "audio/wav"
    assert infer_audio_mime("query.webm") == "audio/webm"
    assert infer_audio_mime("clip.ogg") == "audio/ogg"
    assert infer_audio_mime("voice.m4a") == "audio/mp4"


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
