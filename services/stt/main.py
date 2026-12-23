"""faster-whisper Speech-to-Text microservice (:8100)."""

import io
import os
import tempfile
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile

from shared.schemas import HealthResponse, SttResponse
from shared.settings import get_settings

_model: Any = None


def _get_whisper_model(model_size: str) -> Any:
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        _model = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _model


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    settings = get_settings()
    if settings.app_env != "test":
        try:
            _get_whisper_model(settings.stt_model)
        except Exception:
            pass
    yield


app = FastAPI(title="NSBM Bot STT Service", version="1.0.0", lifespan=_lifespan)


def _wav_duration_seconds(audio_bytes: bytes) -> float:
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate() or 16000
            return frames / float(rate)
    except Exception:
        return 0.0


@app.get("/v1/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/v1/stt", response_model=SttResponse)
async def transcribe(
    audio: UploadFile = File(...),
    language: str | None = Form(default="en"),
    x_internal_key: str | None = Header(default=None),
) -> SttResponse:
    settings = get_settings()
    if x_internal_key != settings.internal_api_key:
        raise HTTPException(status_code=401, detail="Invalid internal API key")

    audio_bytes = await audio.read()
    if len(audio_bytes) > settings.max_audio_bytes:
        raise HTTPException(status_code=413, detail="Audio payload too large")

    duration = _wav_duration_seconds(audio_bytes)
    if duration > settings.max_audio_seconds:
        raise HTTPException(status_code=413, detail="Audio duration exceeds limit")

    if settings.app_env == "test":
        return SttResponse(
            transcript="Tell me about BSc Software Engineering at NSBM",
            confidence=0.95,
            language=language or "en",
            duration_s=duration,
        )

    suffix = Path(audio.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        model = _get_whisper_model(settings.stt_model)
        segments, info = model.transcribe(tmp_path, language=language or "en")
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return SttResponse(
            transcript=text,
            confidence=0.9 if text else 0.0,
            language=getattr(info, "language", language or "en"),
            duration_s=getattr(info, "duration", duration),
        )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
