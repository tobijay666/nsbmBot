"""Authoritative Pydantic v2 request/response contracts (v1)."""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorEnvelope(BaseModel):
    error: ErrorDetail


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None
    channel: Literal["web", "kiosk", "api"] = "web"


class Citation(BaseModel):
    doc_id: str
    title: str
    source_url: str | None = None
    chunk_id: str


class GuardrailInfo(BaseModel):
    intent: Literal["in_scope", "out_of_scope", "ambiguous", "unsafe"]
    action: Literal["answer", "template", "clarify", "block"]
    confidence: float = Field(ge=0.0, le=1.0)


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    guardrail: GuardrailInfo
    degraded: bool = False
    usage: dict[str, int] = Field(default_factory=dict)


class LatencyBreakdown(BaseModel):
    stt: float = 0.0
    total: float = 0.0


class VoiceResponse(ChatResponse):
    transcript: str
    stt_confidence: float = Field(ge=0.0, le=1.0)
    audio_b64: str | None = None
    tts_error: str | None = None
    latency_ms: LatencyBreakdown = Field(default_factory=LatencyBreakdown)


class SttResponse(BaseModel):
    transcript: str
    confidence: float = Field(ge=0.0, le=1.0)
    language: str = "en"
    duration_s: float = 0.0


class TtsRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    voice: str | None = None


class IngestRequest(BaseModel):
    manifest_path: str = "corpus/manifest.yaml"
    docs_dir: str = "corpus/docs"
    doc_ids: list[str] | None = None


class IngestAccepted(BaseModel):
    job_id: str


class IngestJob(BaseModel):
    job_id: str
    status: Literal["queued", "running", "succeeded", "failed"]
    docs_processed: int = 0
    chunks_upserted: int = 0
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class PurgeResponse(BaseModel):
    purged: int


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    status: Literal["ready", "degraded"]
    checks: dict[str, bool]
