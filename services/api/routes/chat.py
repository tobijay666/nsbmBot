"""Text chat route (/v1/chat)."""

import time
import uuid

from fastapi import APIRouter, Request

from services.api.deps import AppContainer
from services.api.obs.metrics import CHAT_LATENCY
from services.api.ratelimit import get_client_ip
from shared.errors import AppError
from shared.schemas import ChatRequest, ChatResponse

router = APIRouter(prefix="/v1", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, request: Request) -> ChatResponse:
    container: AppContainer = request.app.state.container
    client_ip = get_client_ip(request)
    allowed, retry_after = container.rate_limiter.check(client_ip)
    if not allowed:
        raise AppError(
            status_code=429,
            code="rate_limit_exceeded",
            message="Rate limit exceeded. Please retry shortly.",
            headers={"Retry-After": str(retry_after)},
        )

    session_id = body.session_id or str(uuid.uuid4())
    t0 = time.perf_counter()
    try:
        return await container.router.handle_chat(
            message=body.message,
            session_id=session_id,
            channel=body.channel,
        )
    finally:
        CHAT_LATENCY.observe(time.perf_counter() - t0)
