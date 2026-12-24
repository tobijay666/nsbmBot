"""Voice query route (/v1/voice/query) — orchestrates STT -> Chat -> TTS."""

import base64
import logging
import time
import uuid
from typing import Annotated

import httpx
from fastapi import APIRouter, File, Form, Request, Response, UploadFile

from prompts.templates import CLARIFY_AUDIO_TEMPLATE
from services.api.obs.metrics import VOICE_REQUESTS
from shared.errors import AppError
from shared.schemas import GuardrailInfo, LatencyBreakdown, TtsRequest, VoiceResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["voice"])


@router.post("/voice/query", response_model=VoiceResponse)
async def voice_query(
    request: Request,
    audio: Annotated[UploadFile, File(...)],
    session_id: Annotated[str | None, Form()] = None,
    channel: Annotated[str, Form()] = "kiosk",
) -> VoiceResponse:
    container = request.app.state.container
    client_ip = request.client.host if request.client else "unknown"
    allowed, retry_after = container.rate_limiter.check(client_ip)
    if not allowed:
        raise AppError(
            status_code=429,
            code="rate_limit_exceeded",
            message="Rate limit exceeded. Please retry shortly.",
            headers={"Retry-After": str(retry_after)},
        )

    t_start = time.perf_counter()
    audio_bytes = await audio.read()
    if len(audio_bytes) > container.settings.max_audio_bytes:
        raise AppError(
            status_code=413,
            code="audio_too_large",
            message=f"Audio exceeds maximum allowed size of {container.settings.max_audio_bytes} bytes.",
        )

    sid = session_id or str(uuid.uuid4())

    # Step 1: STT (audio never reaches the LLM)
    t_stt = time.perf_counter()
    try:
        stt_res = await container.stt_client.transcribe(
            audio_bytes=audio_bytes,
            filename=audio.filename or "audio.wav",
            language="en",
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 413:
            VOICE_REQUESTS.labels(status="audio_too_large").inc()
            raise AppError(
                status_code=413,
                code="audio_too_large",
                message="Audio exceeds maximum allowed size or duration.",
            ) from exc
        logger.warning("STT HTTP error (%s): %s", exc.response.status_code, exc)
        VOICE_REQUESTS.labels(status="stt_unavailable").inc()
        raise AppError(
            status_code=503,
            code="stt_unavailable",
            message="Speech-to-text service is currently unavailable. Please use text chat.",
        ) from exc
    except Exception as exc:
        logger.warning("STT service call failed: %s", exc)
        VOICE_REQUESTS.labels(status="stt_unavailable").inc()
        raise AppError(
            status_code=503,
            code="stt_unavailable",
            message="Speech-to-text service is currently unavailable. Please use text chat.",
        ) from exc
    stt_ms = (time.perf_counter() - t_stt) * 1000.0

    transcript = stt_res.transcript.strip()
    if not transcript or len(transcript) < 2:
        VOICE_REQUESTS.labels(status="clarify").inc()
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return VoiceResponse(
            session_id=sid,
            reply=CLARIFY_AUDIO_TEMPLATE,
            citations=[],
            confidence=0.0,
            guardrail=GuardrailInfo(intent="ambiguous", action="clarify", confidence=1.0),
            transcript=transcript,
            stt_confidence=stt_res.confidence,
            audio_b64=None,
            latency_ms=LatencyBreakdown(stt=round(stt_ms, 2), total=round(total_ms, 2)),
        )

    # Step 2: Text Chat pipeline
    chat_res = await container.router.handle_chat(
        message=transcript,
        session_id=sid,
        channel=channel if channel in ("web", "kiosk", "api") else "kiosk",
    )

    # Step 3: TTS (graceful degradation if TTS fails)
    audio_b64: str | None = None
    tts_error: str | None = None
    try:
        wav_bytes = await container.tts_client.synthesize(
            text=chat_res.reply,
            voice=container.settings.tts_voice,
        )
        audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
    except Exception as exc:
        logger.warning("TTS synthesis degraded: %s", exc)
        tts_error = "tts_unavailable"

    total_ms = (time.perf_counter() - t_start) * 1000.0
    VOICE_REQUESTS.labels(status="ok" if tts_error is None else "tts_degraded").inc()
    return VoiceResponse(
        **chat_res.model_dump(),
        transcript=transcript,
        stt_confidence=stt_res.confidence,
        audio_b64=audio_b64,
        tts_error=tts_error,
        latency_ms=LatencyBreakdown(stt=round(stt_ms, 2), total=round(total_ms, 2)),
    )


@router.post("/voice/tts")
async def voice_tts(body: TtsRequest, request: Request) -> Response:
    """Synthesize spoken WAV audio for a text reply via the backend TTS service."""
    container = request.app.state.container
    client_ip = request.client.host if request.client else "unknown"
    allowed, retry_after = container.rate_limiter.check(client_ip)
    if not allowed:
        raise AppError(
            status_code=429,
            code="rate_limit_exceeded",
            message="Rate limit exceeded. Please retry shortly.",
            headers={"Retry-After": str(retry_after)},
        )

    try:
        wav_bytes = await container.tts_client.synthesize(
            text=body.text,
            voice=body.voice or container.settings.tts_voice,
        )
    except Exception as exc:
        logger.warning("TTS synthesis failed: %s", exc)
        raise AppError(
            status_code=503,
            code="tts_unavailable",
            message="Text-to-speech service is currently unavailable.",
        ) from exc

    return Response(content=wav_bytes, media_type="audio/wav")
