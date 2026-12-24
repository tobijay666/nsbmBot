"""faster-whisper Speech-to-Text microservice (:8100)."""

import gc
import io
import logging
import wave
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile

from shared.schemas import HealthResponse, SttResponse
from shared.settings import get_settings

logger = logging.getLogger(__name__)
_model: Any = None
_TARGET_SAMPLE_RATE = 16000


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
            logger.info("Preloaded WhisperModel('%s') successfully.", settings.stt_model)
        except Exception as exc:
            logger.warning("Could not preload WhisperModel('%s') at startup: %s", settings.stt_model, exc)
    yield


app = FastAPI(title="NSBM Bot STT Service", version="1.0.0", lifespan=_lifespan)


def _wav_duration_seconds(audio_bytes: bytes) -> float:
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate() or _TARGET_SAMPLE_RATE
            return frames / float(rate)
    except Exception:
        return 0.0


def _decode_wav_to_float32(audio_bytes: bytes, target_sr: int = _TARGET_SAMPLE_RATE) -> Any | None:
    """Decode standard PCM WAV bytes directly to 16 kHz mono float32 without PyAV."""
    import numpy as np

    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
    except Exception:
        return None

    if not frames or rate <= 0 or channels <= 0:
        return np.zeros(0, dtype=np.float32)

    if sampwidth == 2:
        pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        pcm = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        pcm = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        return None

    if channels > 1:
        usable = (len(pcm) // channels) * channels
        pcm = pcm[:usable].reshape(-1, channels).mean(axis=1)

    if rate != target_sr and len(pcm) > 1:
        target_len = max(1, int(round(len(pcm) * target_sr / float(rate))))
        src_x = np.linspace(0.0, 1.0, num=len(pcm), endpoint=False)
        dst_x = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        pcm = np.interp(dst_x, src_x, pcm).astype(np.float32)

    return pcm.astype(np.float32, copy=False)


def _decode_with_pyav(audio_bytes: bytes, target_sr: int = _TARGET_SAMPLE_RATE) -> Any:
    """Decode non-WAV formats (WebM/Opus/MP4/OGG/MP3) with PyAV <19 and >=19 compatibility."""
    import av
    import numpy as np

    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=target_sr)
    raw_buffer = io.BytesIO()
    dtype = None

    with av.open(io.BytesIO(audio_bytes), mode="r") as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                dtype = arr.dtype
                raw_buffer.write(arr.tobytes())
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            dtype = arr.dtype
            raw_buffer.write(arr.tobytes())

    del resampler
    gc.collect()

    if dtype is None:
        return np.zeros(0, dtype=np.float32)
    pcm = np.frombuffer(raw_buffer.getbuffer(), dtype=dtype).astype(np.float32) / 32768.0
    return pcm


def _decode_audio_to_float32(audio_bytes: bytes, target_sr: int = _TARGET_SAMPLE_RATE) -> Any:
    """Decode incoming audio bytes into a 16 kHz mono float32 numpy array."""
    wav_audio = _decode_wav_to_float32(audio_bytes, target_sr=target_sr)
    if wav_audio is not None:
        return wav_audio
    return _decode_with_pyav(audio_bytes, target_sr=target_sr)


@app.get("/v1/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/v1/stt", response_model=SttResponse)
async def transcribe(
    audio: Annotated[UploadFile, File(...)],
    language: Annotated[str | None, Form()] = "en",
    x_internal_key: Annotated[str | None, Header()] = None,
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

    try:
        try:
            model = _get_whisper_model(settings.stt_model)
        except ModuleNotFoundError as exc:
            logger.error("faster-whisper is not installed: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="STT engine not installed. Run: pip install '.[stt]'",
            ) from exc

        audio_array = _decode_audio_to_float32(audio_bytes, target_sr=_TARGET_SAMPLE_RATE)
        decoded_duration = len(audio_array) / float(_TARGET_SAMPLE_RATE)
        if decoded_duration > settings.max_audio_seconds:
            raise HTTPException(status_code=413, detail="Audio duration exceeds limit")
        if len(audio_array) == 0:
            return SttResponse(
                transcript="",
                confidence=0.0,
                language=language or "en",
                duration_s=0.0,
            )

        segments, info = model.transcribe(audio_array, language=language or "en")
        final_duration = float(getattr(info, "duration", decoded_duration) or decoded_duration)
        if final_duration > settings.max_audio_seconds:
            raise HTTPException(status_code=413, detail="Audio duration exceeds limit")

        text = " ".join(seg.text.strip() for seg in segments).strip()
        return SttResponse(
            transcript=text,
            confidence=0.9 if text else 0.0,
            language=getattr(info, "language", language or "en"),
            duration_s=final_duration,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("STT transcription failed for %s: %s", audio.filename, exc)
        raise HTTPException(status_code=500, detail=f"STT transcription failed: {exc}") from exc
