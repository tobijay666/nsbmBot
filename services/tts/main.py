"""Text-to-Speech microservice (:8200) with Piper + cross-platform native OS fallbacks."""

import io
import logging
import os
import platform
import re
import shutil
import struct
import subprocess
import tempfile
import wave
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Response

from shared.schemas import HealthResponse, TtsRequest
from shared.settings import get_settings

logger = logging.getLogger(__name__)
app = FastAPI(title="NSBM Bot TTS Service", version="1.0.0")


def _silent_wav(duration_s: float = 0.25, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(duration_s * sample_rate))
    return buf.getvalue()


def _clean_for_speech(text: str) -> str:
    """Strip Markdown syntax, citation tags, and raw URLs before speech synthesis."""
    cleaned = re.sub(
        r"\s*\(\s*\[(?:doc_id|foc-[a-z0-9-]+)\](?:\s*,\s*\[(?:doc_id|foc-[a-z0-9-]+)\])*\s*\)",
        "",
        text,
        flags=re.I,
    )
    cleaned = re.sub(r"\s*\[(?:doc_id|foc-[a-z0-9-]+)\]", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", "the official NSBM website", cleaned)
    cleaned = re.sub(r"\s*\(\s*\)", "", cleaned)
    cleaned = re.sub(r"^#{1,6}\s+", "", cleaned, flags=re.M)
    cleaned = re.sub(r"[*_`]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _wav_has_audio(wav_bytes: bytes) -> bool:
    """Return True if wav_bytes is a valid non-silent 16-bit PCM WAV."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = wf.getnframes()
            if frames <= 0 or wf.getsampwidth() != 2:
                return False
            raw = wf.readframes(min(frames, 44100))
        if len(raw) < 2:
            return False
        samples = struct.unpack(f"<{len(raw) // 2}h", raw)
        return any(abs(s) > 32 for s in samples[::8])
    except Exception:
        return False


def _resolve_piper_model(voice: str) -> Path | None:
    """Locate a Piper .onnx model via env var, local ./models, or Docker /models."""
    candidates: list[Path] = []
    env_path = os.getenv("PIPER_MODEL_PATH", "").strip()
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(Path("models") / f"{voice}.onnx")
    candidates.append(Path("/models") / f"{voice}.onnx")
    for path in candidates:
        if path.is_file():
            return path
    return None


def _synthesize_piper(text: str, voice: str) -> bytes | None:
    piper_bin = shutil.which("piper")
    if not piper_bin:
        return None
    model_path = _resolve_piper_model(voice)
    if model_path is None:
        logger.warning("Piper binary found, but model '%s.onnx' was not found.", voice)
        return None

    proc = subprocess.run(
        [piper_bin, "--model", str(model_path), "--output-raw"],
        input=text.encode("utf-8"),
        capture_output=True,
        timeout=20,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        logger.warning("Piper synthesis failed (rc=%s): %s", proc.returncode, proc.stderr.decode("utf-8", "ignore"))
        return None

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(proc.stdout)
    return buf.getvalue()


def _synthesize_native_os(text: str) -> bytes | None:
    """Cross-platform offline OS TTS fallback for local runs without Piper."""
    system = platform.system()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        if system == "Darwin":
            say_bin = shutil.which("say")
            if not say_bin:
                return None
            proc = subprocess.run(
                [say_bin, "-o", str(tmp_path), "--file-format=WAVE", "--data-format=LEI16@22050", text],
                capture_output=True,
                timeout=20,
                check=False,
            )
            if proc.returncode != 0:
                return None
        elif system == "Windows":
            ps_bin = shutil.which("powershell") or shutil.which("pwsh")
            if not ps_bin:
                return None
            script = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$s.SetOutputToWaveFile($env:NSBM_TTS_OUT); "
                "$s.Speak($env:NSBM_TTS_TEXT); "
                "$s.Dispose()"
            )
            env = {**os.environ, "NSBM_TTS_TEXT": text, "NSBM_TTS_OUT": str(tmp_path)}
            proc = subprocess.run(
                [ps_bin, "-NoProfile", "-NonInteractive", "-Command", script],
                env=env,
                capture_output=True,
                timeout=20,
                check=False,
            )
            if proc.returncode != 0:
                return None
        else:
            espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
            if not espeak_bin:
                return None
            proc = subprocess.run(
                [espeak_bin, "-w", str(tmp_path), text],
                capture_output=True,
                timeout=20,
                check=False,
            )
            if proc.returncode != 0:
                return None

        if tmp_path.is_file():
            wav_bytes = tmp_path.read_bytes()
            if _wav_has_audio(wav_bytes):
                return wav_bytes
        return None
    except Exception as exc:
        logger.warning("Native OS TTS fallback failed on %s: %s", system, exc)
        return None
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.get("/v1/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/v1/tts")
async def synthesize(
    body: TtsRequest,
    x_internal_key: str | None = Header(default=None),
) -> Response:
    settings = get_settings()
    if x_internal_key != settings.internal_api_key:
        raise HTTPException(status_code=401, detail="Invalid internal API key")

    if settings.app_env == "test":
        return Response(content=_silent_wav(), media_type="audio/wav")

    speech_text = _clean_for_speech(body.text)
    if not speech_text:
        return Response(content=_silent_wav(), media_type="audio/wav")

    voice = body.voice or settings.tts_voice
    wav_bytes = _synthesize_piper(speech_text, voice)
    if wav_bytes is None:
        wav_bytes = _synthesize_native_os(speech_text)
    if wav_bytes is None:
        logger.warning("No local TTS engine available; returning silent fallback WAV.")
        wav_bytes = _silent_wav()

    return Response(content=wav_bytes, media_type="audio/wav")
