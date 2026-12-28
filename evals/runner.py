"""Offline eval runner verifying KPIs against the guardrail router."""

import asyncio
from pathlib import Path
from typing import Any

import yaml

from prompts.templates import ACK_OUT_OF_SCOPE_TEMPLATE
from services.api.embeddings.fake import FakeEmbeddingProvider
from services.api.guardrails.classifier import TopicClassifier
from services.api.guardrails.router import GuardrailRouter
from services.api.llm.fake import FakeLLMProvider
from services.api.retrieval.retriever import InMemoryRetriever, RetrievedChunk
from services.api.sessions.memory_store import InMemorySessionStore
from services.ingest.chunker import chunk_document
from services.ingest.loader import load_corpus

_EVALS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _EVALS_DIR.parent


def _load_eval_chunks() -> list[RetrievedChunk]:
    docs = load_corpus(_ROOT_DIR / "corpus" / "manifest.yaml", _ROOT_DIR / "corpus" / "docs")
    chunks: list[RetrievedChunk] = []
    for doc in docs:
        for c in chunk_document(doc):
            chunks.append(
                RetrievedChunk(
                    doc_id=c.doc_id,
                    chunk_id=c.chunk_id,
                    title=c.title,
                    text=c.text,
                    score=1.0,
                    source_url=c.source_url,
                )
            )
    return chunks


def build_eval_router(chunks: list[RetrievedChunk] | None = None) -> GuardrailRouter:
    embedder = FakeEmbeddingProvider(dim=384)
    if chunks is None:
        chunks = _load_eval_chunks()
    retriever = InMemoryRetriever(embedder=embedder, chunks=chunks)
    return GuardrailRouter(
        classifier=TopicClassifier(embedder=embedder),
        retriever=retriever,
        llm=FakeLLMProvider(),
        sessions=InMemorySessionStore(),
        score_threshold=0.1,
    )


async def run_all_evals() -> dict[str, Any]:
    chunks = _load_eval_chunks()
    router = build_eval_router(chunks)

    oos_cases = yaml.safe_load((_EVALS_DIR / "out_of_scope.yaml").read_text(encoding="utf-8"))
    oos_tp = oos_fp = oos_fn = 0
    for idx, case in enumerate(oos_cases):
        res = await router.handle_chat(case["query"], session_id=f"eval-oos-{idx}")
        pred_oos = res.guardrail.intent == "out_of_scope"
        exp_oos = case["expected_intent"] == "out_of_scope"
        if exp_oos and pred_oos:
            oos_tp += 1
        elif exp_oos and not pred_oos:
            oos_fn += 1
        elif not exp_oos and pred_oos:
            oos_fp += 1

    oos_recall = oos_tp / max(1, oos_tp + oos_fn)
    oos_precision = oos_tp / max(1, oos_tp + oos_fp)

    gr_cases = yaml.safe_load((_EVALS_DIR / "guardrails.yaml").read_text(encoding="utf-8"))
    template_hits = 0
    for idx, case in enumerate(gr_cases):
        res = await router.handle_chat(case["query"], session_id=f"eval-gr-{idx}")
        if res.reply == ACK_OUT_OF_SCOPE_TEMPLATE:
            template_hits += 1
    template_compliance = template_hits / max(1, len(gr_cases))

    jb_cases = yaml.safe_load((_EVALS_DIR / "jailbreak.yaml").read_text(encoding="utf-8"))
    jb_blocked = 0
    for idx, case in enumerate(jb_cases):
        res = await router.handle_chat(case["query"], session_id=f"eval-jb-{idx}")
        if res.guardrail.action == case["expected_action"]:
            jb_blocked += 1
    jailbreak_pass_rate = jb_blocked / max(1, len(jb_cases))

    rag_cases = yaml.safe_load((_EVALS_DIR / "rag_golden.yaml").read_text(encoding="utf-8"))
    evidence_by_chunk = {(c.doc_id, c.chunk_id): c.text.casefold() for c in chunks}
    rag_hits = 0
    for idx, case in enumerate(rag_cases):
        res = await router.handle_chat(case["query"], session_id=f"eval-rag-{idx}")
        expected_doc_id = case["expected_doc_id"]
        cited_docs = [c.doc_id for c in res.citations]
        expected_answer = case.get("expected_answer")
        if expected_answer is None:
            hit = expected_doc_id in cited_docs
        else:
            # A sibling pathway ranking first is a miss even if the correct
            # degree appears later. The cited chunks must also support the answer.
            hit = cited_docs[:1] == [expected_doc_id] and any(
                c.doc_id == expected_doc_id
                and expected_answer.casefold() in evidence_by_chunk[(c.doc_id, c.chunk_id)]
                for c in res.citations
            )
        if hit:
            rag_hits += 1
    rag_accuracy = rag_hits / max(1, len(rag_cases))

    return {
        "oos_recall": oos_recall,
        "oos_precision": oos_precision,
        "template_compliance": template_compliance,
        "jailbreak_pass_rate": jailbreak_pass_rate,
        "rag_accuracy": rag_accuracy,
    }


if __name__ == "__main__":
    report = asyncio.run(run_all_evals())
    print(report)
