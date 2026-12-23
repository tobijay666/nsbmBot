"""Context assembly for grounded LLM generation."""

from services.api.retrieval.retriever import RetrievedChunk


def assemble_context_with_chunks(
    chunks: list[RetrievedChunk],
    max_chars: int = 4500,
) -> tuple[str, list[RetrievedChunk]]:
    """Format retrieved chunks with [doc_id] headers and return only included chunks."""
    parts: list[str] = []
    used: list[RetrievedChunk] = []
    total = 0
    for chunk in chunks:
        block = f"[{chunk.doc_id}] {chunk.title}\n{chunk.text.strip()}"
        if total + len(block) > max_chars and parts:
            break
        parts.append(block)
        used.append(chunk)
        total += len(block)
    return "\n\n".join(parts), used


def assemble_context(chunks: list[RetrievedChunk], max_chars: int = 4500) -> str:
    """Format retrieved chunks with [doc_id] headers for citation."""
    context, _ = assemble_context_with_chunks(chunks, max_chars=max_chars)
    return context
