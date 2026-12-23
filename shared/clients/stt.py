"""STT service protocol and HTTP client."""

from typing import Protocol

import httpx

from shared.schemas import SttResponse


class SttClient(Protocol):
    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language: str | None = "en",
    ) -> SttResponse: ...


class HttpSttClient:
    """Async HTTP client for the faster-whisper STT microservice."""

    def __init__(self, base_url: str, internal_api_key: str, timeout_s: float = 60.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._headers = {"X-Internal-Key": internal_api_key}
        self._timeout = timeout_s

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language: str | None = "en",
    ) -> SttResponse:
        files = {"audio": (filename, audio_bytes, "audio/wav")}
        data = {"language": language} if language else {}
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                f"{self._base_url}/v1/stt",
                files=files,
                data=data,
                headers=self._headers,
            )
            resp.raise_for_status()
            return SttResponse.model_validate(resp.json())
