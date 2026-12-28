"""Health, readiness, and Prometheus metrics routes."""

from typing import Literal

import httpx
from fastapi import APIRouter, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from shared.schemas import HealthResponse, ReadyResponse

router = APIRouter()


@router.get("/v1/health", response_model=HealthResponse, tags=["ops"])
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/v1/ready", response_model=ReadyResponse, tags=["ops"])
async def ready(request: Request) -> ReadyResponse:
    container = request.app.state.container
    qdrant_ok = await container.retriever.ping()

    async def _ping_http(url: str) -> bool:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(f"{url.rstrip('/')}/v1/health")
                return r.status_code == 200
        except Exception:
            return False

    stt_ok = await _ping_http(container.settings.stt_url)
    tts_ok = await _ping_http(container.settings.tts_url)
    checks = {"qdrant": qdrant_ok, "stt": stt_ok, "tts": tts_ok}
    status: Literal["ready", "degraded"] = "ready" if all(checks.values()) else "degraded"
    return ReadyResponse(status=status, checks=checks)


@router.get("/metrics", tags=["ops"])
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
