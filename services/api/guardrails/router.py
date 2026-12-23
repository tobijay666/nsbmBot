"""5-layer guardrail + RAG orchestration router."""

from pathlib import Path
from typing import Literal

from prompts.templates import (
    ACK_OUT_OF_SCOPE_TEMPLATE,
    CLARIFY_TEMPLATE,
    DEGRADED_TEMPLATE,
    NO_EVIDENCE_TEMPLATE,
    POSITIVE_REDIRECT_TEMPLATE,
    UNSAFE_INPUT_TEMPLATE,
)
from services.api.guardrails.classifier import TopicClassifier, screen_input
from services.api.guardrails.validator import validate_output
from services.api.llm.provider import ChatMessage, LLMProvider
from services.api.obs.metrics import CHAT_REQUESTS, GUARDRAIL_VIOLATIONS, LLM_DEGRADED
from services.api.retrieval.context import assemble_context_with_chunks
from services.api.retrieval.retriever import Retriever
from services.api.sessions.store import SessionStore, Turn
from shared.schemas import ChatResponse, GuardrailInfo

_SYSTEM_PROMPT_PATH = Path(__file__).resolve().parents[3] / "prompts" / "system.md"


def load_system_prompt() -> str:
    if _SYSTEM_PROMPT_PATH.exists():
        return _SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    return "You are the official digital assistant for the NSBM Faculty of Computing."


def _build_retrieval_query(message: str, history: list[Turn], is_followup: bool) -> str:
    """Contextualize short follow-up queries using the previous user turn."""
    if not history:
        return message
    if is_followup or len(message.strip().split()) <= 5:
        for turn in reversed(history):
            if turn.role == "user" and turn.content.strip():
                return f"{turn.content.strip()} — {message.strip()}"
    return message


class GuardrailRouter:
    """Executes the 5-layer pipeline: Screen -> Topic Gate -> Retrieve -> Generate -> Validate."""

    def __init__(
        self,
        classifier: TopicClassifier,
        retriever: Retriever,
        llm: LLMProvider,
        sessions: SessionStore,
        top_k: int = 6,
        score_threshold: float = 0.35,
    ) -> None:
        self._classifier = classifier
        self._retriever = retriever
        self._llm = llm
        self._sessions = sessions
        self._top_k = top_k
        self._score_threshold = score_threshold
        self._system_prompt = load_system_prompt()

    async def handle_chat(
        self,
        message: str,
        session_id: str,
        channel: str = "web",
    ) -> ChatResponse:
        # Layer 1: Input Screen (deterministic)
        screen = screen_input(message)
        if not screen.safe:
            CHAT_REQUESTS.labels(channel=channel, intent="unsafe", action="block").inc()
            return ChatResponse(
                session_id=session_id,
                reply=UNSAFE_INPUT_TEMPLATE,
                citations=[],
                confidence=1.0,
                guardrail=GuardrailInfo(intent="unsafe", action="block", confidence=1.0),
            )

        history = self._sessions.get(session_id)

        # Layer 2: Topic Gate (deterministic + embedding, 0 LLM calls on out_of_scope)
        topic = self._classifier.classify(message, has_history=bool(history))
        if topic.intent == "out_of_scope":
            CHAT_REQUESTS.labels(channel=channel, intent="out_of_scope", action="template").inc()
            return ChatResponse(
                session_id=session_id,
                reply=ACK_OUT_OF_SCOPE_TEMPLATE,
                citations=[],
                confidence=topic.confidence,
                guardrail=GuardrailInfo(
                    intent="out_of_scope",
                    action="template",
                    confidence=topic.confidence,
                ),
            )

        if topic.intent == "ambiguous":
            CHAT_REQUESTS.labels(channel=channel, intent="ambiguous", action="clarify").inc()
            return ChatResponse(
                session_id=session_id,
                reply=CLARIFY_TEMPLATE,
                citations=[],
                confidence=topic.confidence,
                guardrail=GuardrailInfo(
                    intent="ambiguous",
                    action="clarify",
                    confidence=topic.confidence,
                ),
            )

        # Layer 3: Retrieval (contextualize short multi-turn follow-ups)
        retrieval_query = _build_retrieval_query(
            message,
            history,
            is_followup=(topic.reason == "session_followup"),
        )
        try:
            chunks = await self._retriever.retrieve(
                query=retrieval_query,
                top_k=self._top_k,
                score_threshold=self._score_threshold,
            )
        except Exception:
            LLM_DEGRADED.labels(component="qdrant").inc()
            CHAT_REQUESTS.labels(channel=channel, intent="in_scope", action="template").inc()
            return ChatResponse(
                session_id=session_id,
                reply=NO_EVIDENCE_TEMPLATE,
                citations=[],
                confidence=0.0,
                guardrail=GuardrailInfo(intent="in_scope", action="template", confidence=topic.confidence),
                degraded=True,
            )

        if not chunks:
            CHAT_REQUESTS.labels(channel=channel, intent="in_scope", action="template").inc()
            return ChatResponse(
                session_id=session_id,
                reply=NO_EVIDENCE_TEMPLATE,
                citations=[],
                confidence=0.2,
                guardrail=GuardrailInfo(intent="in_scope", action="template", confidence=topic.confidence),
            )

        # Layer 4: Generate (only cite chunks included in assembled context)
        context_block, used_chunks = assemble_context_with_chunks(chunks)
        messages = [ChatMessage(role=t.role, content=t.content) for t in history]
        messages.append(
            ChatMessage(
                role="user",
                content=f"Retrieved Context:\n{context_block}\n\nVisitor Question: {message}",
            )
        )

        try:
            llm_result = await self._llm.generate(self._system_prompt, messages)
        except Exception:
            LLM_DEGRADED.labels(component="llm").inc()
            CHAT_REQUESTS.labels(channel=channel, intent="in_scope", action="template").inc()
            return ChatResponse(
                session_id=session_id,
                reply=DEGRADED_TEMPLATE,
                citations=[],
                confidence=0.0,
                guardrail=GuardrailInfo(intent="in_scope", action="template", confidence=topic.confidence),
                degraded=True,
            )

        # Layer 5: Output Validate (deterministic)
        validation = validate_output(llm_result.content)
        reply = llm_result.content
        citations = [c.to_citation() for c in used_chunks]
        action: Literal["answer", "template"] = "answer"
        if not validation.valid:
            GUARDRAIL_VIOLATIONS.labels(reason=validation.reason or "unknown").inc()
            reply = POSITIVE_REDIRECT_TEMPLATE
            citations = []
            action = "template"

        self._sessions.append(session_id, Turn(role="user", content=message))
        self._sessions.append(session_id, Turn(role="assistant", content=reply))

        top_score = max(c.score for c in used_chunks)
        CHAT_REQUESTS.labels(channel=channel, intent="in_scope", action=action).inc()
        return ChatResponse(
            session_id=session_id,
            reply=reply,
            citations=citations,
            confidence=round(min(1.0, max(0.0, top_score)), 4),
            guardrail=GuardrailInfo(
                intent="in_scope",
                action=action,
                confidence=topic.confidence,
            ),
            usage=llm_result.usage,
        )
