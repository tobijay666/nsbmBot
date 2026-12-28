"""Text-to-Speech microservice (:8200) with Neural (edge-tts), Piper & OS fallbacks."""

import asyncio
import gc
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
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Response

from shared.schemas import HealthResponse, TtsRequest
from shared.settings import get_settings

logger = logging.getLogger(__name__)
app = FastAPI(title="NSBM Bot TTS Service", version="1.0.0")
_DEFAULT_EDGE_VOICE = "en-US-AvaNeural"


def _silent_wav(duration_s: float = 0.25, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(duration_s * sample_rate))
    return buf.getvalue()


def _clean_for_speech(text: str) -> str:
    """Strip Markdown syntax, citation tags, and raw URLs with natural sentence pauses."""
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
    cleaned = re.sub(r"\(Hons\.?\)|\(Honors?\)", "Honours", cleaned, flags=re.I)
    cleaned = re.sub(r"^#{1,6}\s+", "", cleaned, flags=re.M)
    cleaned = re.sub(r"^\s*[-*•]\s+", "", cleaned, flags=re.M)
    cleaned = re.sub(r"[*_`]+", "", cleaned)

    # Ensure headings and bullet lines get a natural spoken pause instead of running together
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    spoken_parts: list[str] = []
    for line in lines:
        if line[-1] not in ".!?:;":
            spoken_parts.append(f"{line}.")
        else:
            spoken_parts.append(line)
    return re.sub(r"\s+", " ", " ".join(spoken_parts)).strip()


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


def _resolve_edge_voice(voice: str | None) -> str:
    """Resolve an Edge Neural voice name, mapping Piper-style names to EDGE_TTS_VOICE."""
    if voice and "Neural" in voice:
        return voice.strip()
    env_voice = os.getenv("EDGE_TTS_VOICE", "").strip()
    return env_voice or _DEFAULT_EDGE_VOICE


def _mp3_to_wav(mp3_bytes: bytes, sample_rate: int = 24000) -> bytes | None:
    """Decode MP3 bytes into 16-bit mono PCM WAV via PyAV, macOS afconvert, or ffmpeg."""
    # 1. Pure in-memory decode via PyAV (zero temp files, cross-platform)
    try:
        import av

        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=sample_rate)
        pcm = bytearray()
        with av.open(io.BytesIO(mp3_bytes), mode="r") as container:
            for frame in container.decode(audio=0):
                for rf in resampler.resample(frame):
                    pcm.extend(rf.to_ndarray().tobytes())
            for rf in resampler.resample(None):
                pcm.extend(rf.to_ndarray().tobytes())
        del resampler
        gc.collect()
        if pcm:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(bytes(pcm))
            return buf.getvalue()
    except Exception as exc:
        logger.debug("PyAV MP3->WAV decode unavailable: %s", exc)

    # 2. macOS built-in afconvert fallback
    afconvert = shutil.which("afconvert")
    if afconvert:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f_in:
            f_in.write(mp3_bytes)
            in_path = Path(f_in.name)
        out_path = in_path.with_suffix(".wav")
        try:
            proc = subprocess.run(
                [afconvert, "-f", "WAVE", "-d", f"LEI16@{sample_rate}", "-c", "1", str(in_path), str(out_path)],
                capture_output=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0 and out_path.is_file():
                return out_path.read_bytes()
        finally:
            in_path.unlink(missing_ok=True)
            out_path.unlink(missing_ok=True)

    # 3. ffmpeg fallback (Linux/Windows)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ar", str(sample_rate), "-ac", "1", "-f", "wav", "pipe:1"],
            input=mp3_bytes,
            capture_output=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout

    return None


def _chunk_speech_text(text: str, max_chars: int = 450) -> list[str]:
    """Split long speech text on sentence boundaries for fast parallel neural synthesis."""
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    buf = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if buf and len(buf) + 1 + len(sent) > max_chars:
            chunks.append(buf)
            buf = sent
        else:
            buf = f"{buf} {sent}".strip() if buf else sent
    if buf:
        chunks.append(buf)
    return chunks or [text]


async def _synthesize_edge_neural(text: str, voice: str | None) -> bytes | None:
    """Synthesize natural neural speech via free Microsoft Edge TTS (parallel chunks, auto-fallback)."""
    if os.getenv("TTS_DISABLE_EDGE", "").strip().lower() in ("1", "true", "yes"):
        return None
    try:
        import edge_tts
    except ImportError:
        return None

    edge_voice = _resolve_edge_voice(voice)
    parts = _chunk_speech_text(text, max_chars=450)

    async def _stream_part(part_text: str) -> bytes:
        comm = edge_tts.Communicate(part_text, voice=edge_voice)
        buf = bytearray()
        async for chunk in comm.stream():
            if chunk.get("type") == "audio":
                data = chunk.get("data")
                if isinstance(data, (bytes, bytearray)):
                    buf.extend(data)
        return bytes(buf)

    try:
        mp3_parts = await asyncio.wait_for(
            asyncio.gather(*(_stream_part(p) for p in parts)),
            timeout=25.0,
        )
        # Decode each chunk cleanly to PCM WAV frames and join into one seamless WAV
        pcm_frames = bytearray()
        sample_rate = 24000
        for mp3_bytes in mp3_parts:
            if not mp3_bytes:
                continue
            part_wav = _mp3_to_wav(mp3_bytes, sample_rate=sample_rate)
            if not part_wav:
                return None
            with wave.open(io.BytesIO(part_wav), "rb") as wf_in:
                pcm_frames.extend(wf_in.readframes(wf_in.getnframes()))
        if not pcm_frames:
            return None
        out = io.BytesIO()
        with wave.open(out, "wb") as wf_out:
            wf_out.setnchannels(1)
            wf_out.setsampwidth(2)
            wf_out.setframerate(sample_rate)
            wf_out.writeframes(bytes(pcm_frames))
        wav_bytes = out.getvalue()
        if _wav_has_audio(wav_bytes):
            return wav_bytes
        return None
    except Exception as exc:
        logger.warning(
            "Edge Neural TTS (%s) unavailable (%s: %s), falling back offline.",
            edge_voice,
            type(exc).__name__,
            exc,
        )
        return None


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
    """Cross-platform offline OS TTS fallback for local runs without neural TTS."""
    system = platform.system()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        if system == "Darwin":
            say_bin = shutil.which("say")
            if not say_bin:
                return None
            mac_voice = os.getenv("MACOS_TTS_VOICE", "Samantha").strip() or "Samantha"
            cmd = [say_bin, "-v", mac_voice, "-o", str(tmp_path), "--file-format=WAVE", "--data-format=LEI16@22050", text]
            proc = subprocess.run(cmd, capture_output=True, timeout=20, check=False)
            if proc.returncode != 0:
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
    x_internal_key: Annotated[str | None, Header()] = None,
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
    # 1. Natural Neural TTS (Edge Neural) -> 2. Offline Piper -> 3. Native OS -> 4. Silent WAV
    wav_bytes = await _synthesize_edge_neural(speech_text, voice)
    if wav_bytes is None:
        wav_bytes = _synthesize_piper(speech_text, voice)
    if wav_bytes is None:
        wav_bytes = _synthesize_native_os(speech_text)
    if wav_bytes is None:
        logger.warning("No local TTS engine available; returning silent fallback WAV.")
        wav_bytes = _silent_wav()

    return Response(content=wav_bytes, media_type="audio/wav")
