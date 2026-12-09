from __future__ import annotations

import re

from app.metrics import compute_answer_metrics
from app.models import ChatResponse, DocumentAnalysis, RetrievedChunk
from app.retriever import HybridRetriever, tokenize

_OVERVIEW_PATTERNS = re.compile(
    r"\b(summarize|summary|overview|what is this document about|whole document|main topics|key topics|sections)\b",
    re.IGNORECASE,
)


def _extract_grounded_answer(question: str, retrieved: list[RetrievedChunk]) -> str:
    """Build a concise, strictly extractive answer from the top retrieved chunks."""
    q_terms = set(tokenize(question, drop_stopwords=True))
    scored_sentences: list[tuple[float, str, str]] = []
    seen: set[str] = set()

    for rc in retrieved:
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", rc.chunk.text)
            if len(s.strip()) > 15
        ] or [rc.chunk.text.strip()]

        for sent in sentences:
            norm = re.sub(r"\s+", " ", sent).strip()
            if norm in seen:
                continue
            s_tokens = set(tokenize(norm, drop_stopwords=True))
            overlap = len(q_terms & s_tokens)
            score = (overlap / max(1, len(q_terms))) * 0.65 + rc.score * 0.35
            if overlap > 0 or len(scored_sentences) < 2:
                seen.add(norm)
                scored_sentences.append((score, norm, rc.chunk.chunk_id))

    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    top = scored_sentences[:4]
    if not top:
        first = retrieved[0]
        return f"{first.chunk.text[:400].strip()} [{first.chunk.chunk_id}]"
    return " ".join(f"{sent} [{cid}]" for _, sent, cid in top)


def _build_response(
    document_id: str,
    question: str,
    answer: str,
    answered: bool,
    confidence: float,
    relevant_chunks: list[RetrievedChunk],
    top_k: int,
) -> ChatResponse:
    return ChatResponse(
        document_id=document_id,
        question=question,
        answer=answer,
        answered=answered,
        confidence=confidence,
        metrics=compute_answer_metrics(question, answer, answered, relevant_chunks, top_k),
        relevant_chunks=relevant_chunks,
    )


def answer_question(
    question: str,
    retriever: HybridRetriever,
    analysis: DocumentAnalysis,
    top_k: int = 4,
    min_score: float = 0.10,
) -> ChatResponse:
    """Answer a question strictly from the document and return the supporting chunks."""
    if _OVERVIEW_PATTERNS.search(question) and len(question.split()) <= 14:
        chunks = retriever.chunks
        step = max(1, len(chunks) // top_k)
        sampled = [
            RetrievedChunk(chunk=chunks[i], score=1.0, bm25_score=1.0, tfidf_score=1.0)
            for i in range(0, len(chunks), step)
        ][:top_k]
        sections = ", ".join(analysis.sections[:10]) or "Single section"
        topics = ", ".join(analysis.key_topics[:8]) or "N/A"
        overview = (
            f"Whole-Document Overview ({analysis.filename}, {analysis.total_words} words, "
            f"{analysis.total_chunks} chunks):\n\n"
            f"Summary: {analysis.summary}\n\n"
            f"Sections: {sections}\nKey Topics: {topics}"
        )
        return _build_response(analysis.document_id, question, overview, True, 1.0, sampled, top_k)

    retrieved = retriever.retrieve(query=question, top_k=top_k, min_score=min_score)
    if not retrieved:
        return _build_response(
            analysis.document_id,
            question,
            "I could not find relevant information in the uploaded document to answer that question.",
            False,
            0.0,
            [],
            top_k,
        )

    answer = _extract_grounded_answer(question, retrieved)
    return _build_response(analysis.document_id, question, answer, True, retrieved[0].score, retrieved, top_k)
