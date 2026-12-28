"""TTS service protocol and HTTP client."""

from typing import Protocol

import httpx


class TtsClient(Protocol):
    async def synthesize(self, text: str, voice: str | None = None) -> bytes: ...


class HttpTtsClient:
    """Async HTTP client for the Piper TTS microservice."""

    def __init__(self, base_url: str, internal_api_key: str, timeout_s: float = 35.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._headers = {"X-Internal-Key": internal_api_key}
        self._timeout = timeout_s

    async def synthesize(self, text: str, voice: str | None = None) -> bytes:
        payload: dict[str, str] = {"text": text}
        if voice:
            payload["voice"] = voice
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                f"{self._base_url}/v1/tts",
                json=payload,
                headers=self._headers,
            )
            resp.raise_for_status()
            return resp.content
