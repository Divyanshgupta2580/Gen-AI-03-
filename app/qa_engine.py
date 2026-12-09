from __future__ import annotations

import os
import re

import httpx

from app.metrics import compute_answer_metrics
from app.models import ChatResponse, DocumentAnalysis, RetrievedChunk
from app.retriever import HybridRetriever, tokenize

_OVERVIEW_PATTERNS = re.compile(
    r"\b(summarize|summary|overview|what is this document about|whole document|main topics|key topics|table of contents|sections)\b",
    re.IGNORECASE,
)

_SYSTEM_PROMPT = (
    "You are a strict document-grounded Q&A assistant. "
    "Answer the user's question ONLY using the provided document chunks below. "
    "Every factual claim MUST cite the supporting chunk ID in brackets, e.g. [C1] or [C2]. "
    "Do NOT use any outside knowledge, assumptions, or extrapolation. "
    "If the provided chunks do not contain enough information to answer the question, "
    "respond with exactly: INSUFFICIENT_CONTEXT"
)


def _format_chunks_for_prompt(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for rc in chunks:
        c = rc.chunk
        meta_parts = [c.chunk_id]
        if c.page_number is not None:
            meta_parts.append(f"Page {c.page_number}")
        if c.section and c.section != f"Page {c.page_number}":
            meta_parts.append(f"Section: {c.section}")
        header = " | ".join(meta_parts)
        blocks.append(f"[{header}]\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def _local_grounded_answer(question: str, retrieved: list[RetrievedChunk]) -> str:
    """Synthesize a concise, strictly extractive answer with chunk citations."""
    q_terms = set(tokenize(question, drop_stopwords=True))
    scored_sentences: list[tuple[float, str, str]] = []
    seen_sentences: set[str] = set()

    for rc in retrieved:
        c = rc.chunk
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", c.text)
            if len(s.strip()) > 15
        ]
        if not sentences:
            sentences = [c.text.strip()]

        for sent in sentences:
            norm = re.sub(r"\s+", " ", sent).strip()
            if norm in seen_sentences:
                continue
            s_tokens = set(tokenize(norm, drop_stopwords=True))
            overlap = len(q_terms & s_tokens)
            # Combine sentence-level query overlap with chunk retrieval score
            sent_score = (overlap / max(1, len(q_terms))) * 0.65 + rc.score * 0.35
            if overlap > 0 or len(scored_sentences) < 2:
                seen_sentences.add(norm)
                scored_sentences.append((sent_score, norm, c.chunk_id))

    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    top_sentences = scored_sentences[:4]

    if not top_sentences:
        top = retrieved[0]
        return f"Based on [{top.chunk.chunk_id}]: {top.chunk.text[:400].strip()}"

    lines = [f"{sent} [{cid}]" for _, sent, cid in top_sentences]
    return " ".join(lines)


async def _call_llm(
    provider: str,
    api_key: str | None,
    model: str | None,
    question: str,
    context: str,
) -> str:
    """Call an optional LLM provider (gemini, openai, anthropic, ollama) for grounded synthesis."""
    provider = provider.lower().strip()
    user_content = f"Document Chunks:\n\n{context}\n\nQuestion: {question}"

    async with httpx.AsyncClient(timeout=30.0) as client:
        if provider == "gemini":
            key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not key:
                raise ValueError("Missing Gemini API key.")
            mdl = model or "gemini-2.5-flash"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={key}"
            payload = {
                "system_instruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": user_content}]}],
                "generationConfig": {"temperature": 0.1},
            }
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()

        if provider == "openai":
            key = api_key or os.getenv("OPENAI_API_KEY")
            if not key:
                raise ValueError("Missing OpenAI API key.")
            mdl = model or "gpt-4o-mini"
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": mdl,
                    "temperature": 0.1,
                    "messages": [
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()

        if provider == "anthropic":
            key = api_key or os.getenv("ANTHROPIC_API_KEY")
            if not key:
                raise ValueError("Missing Anthropic API key.")
            mdl = model or "claude-3-5-haiku-latest"
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": key,
                    "anthropic-version": "2023-06-01",
                },
                json={
                    "model": mdl,
                    "max_tokens": 800,
                    "temperature": 0.1,
                    "system": _SYSTEM_PROMPT,
                    "messages": [{"role": "user", "content": user_content}],
                },
            )
            resp.raise_for_status()
            return resp.json()["content"][0]["text"].strip()

        if provider == "ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            mdl = model or "llama3.2"
            resp = await client.post(
                f"{base_url}/api/chat",
                json={
                    "model": mdl,
                    "stream": False,
                    "options": {"temperature": 0.1},
                    "messages": [
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                },
            )
            resp.raise_for_status()
            return resp.json()["message"]["content"].strip()

        raise ValueError(f"Unsupported LLM provider: {provider}")


def _build_response(
    document_id: str,
    question: str,
    answer: str,
    answered: bool,
    mode: str,
    confidence: float,
    relevant_chunks: list[RetrievedChunk],
    top_k: int,
) -> ChatResponse:
    metrics = compute_answer_metrics(
        question=question,
        answer=answer,
        answered=answered,
        relevant_chunks=relevant_chunks,
        top_k=top_k,
    )
    return ChatResponse(
        document_id=document_id,
        question=question,
        answer=answer,
        answered=answered,
        mode=mode,
        confidence=confidence,
        metrics=metrics,
        relevant_chunks=relevant_chunks,
    )


async def answer_question(
    question: str,
    retriever: HybridRetriever,
    analysis: DocumentAnalysis,
    top_k: int = 4,
    min_score: float = 0.10,
    llm_provider: str | None = None,
    llm_api_key: str | None = None,
    llm_model: str | None = None,
) -> ChatResponse:
    """Answer a question strictly from the document and return the supporting chunks."""
    # Handle whole-document overview queries
    if _OVERVIEW_PATTERNS.search(question) and len(question.split()) <= 14:
        chunks = retriever.chunks
        step = max(1, len(chunks) // top_k)
        sampled = [
            RetrievedChunk(chunk=chunks[i], score=1.0, bm25_score=1.0, tfidf_score=1.0, matched_terms=[])
            for i in range(0, len(chunks), step)
        ][:top_k]
        sections_str = ", ".join(analysis.sections[:10]) if analysis.sections else "Single section"
        topics_str = ", ".join(analysis.key_topics[:8]) if analysis.key_topics else "N/A"
        overview = (
            f"Whole-Document Overview ({analysis.filename}, {analysis.total_words} words, "
            f"{analysis.total_chunks} chunks):\n\n"
            f"Summary: {analysis.summary}\n\n"
            f"Sections: {sections_str}\n"
            f"Key Topics: {topics_str}"
        )
        return _build_response(
            document_id=analysis.document_id,
            question=question,
            answer=overview,
            answered=True,
            mode="whole-document-analysis",
            confidence=1.0,
            relevant_chunks=sampled,
            top_k=top_k,
        )

    retrieved = retriever.retrieve(query=question, top_k=top_k, min_score=min_score)

    if not retrieved:
        return _build_response(
            document_id=analysis.document_id,
            question=question,
            answer=(
                "I could not find relevant information in the uploaded document to answer that question. "
                "This chatbot only answers based on the document's contents."
            ),
            answered=False,
            mode="local",
            confidence=0.0,
            relevant_chunks=[],
            top_k=top_k,
        )

    top_confidence = retrieved[0].score

    # Optional LLM synthesis if configured
    if llm_provider and llm_provider.lower() != "local":
        try:
            context = _format_chunks_for_prompt(retrieved)
            llm_reply = await _call_llm(
                provider=llm_provider,
                api_key=llm_api_key,
                model=llm_model,
                question=question,
                context=context,
            )
            if "INSUFFICIENT_CONTEXT" in llm_reply:
                return _build_response(
                    document_id=analysis.document_id,
                    question=question,
                    answer=(
                        "The retrieved document sections do not contain enough information "
                        "to answer this question."
                    ),
                    answered=False,
                    mode=f"llm:{llm_provider.lower()}",
                    confidence=top_confidence,
                    relevant_chunks=retrieved,
                    top_k=top_k,
                )
            return _build_response(
                document_id=analysis.document_id,
                question=question,
                answer=llm_reply,
                answered=True,
                mode=f"llm:{llm_provider.lower()}",
                confidence=top_confidence,
                relevant_chunks=retrieved,
                top_k=top_k,
            )
        except Exception as exc:
            local_ans = _local_grounded_answer(question, retrieved)
            return _build_response(
                document_id=analysis.document_id,
                question=question,
                answer=f"{local_ans}\n\n(Note: LLM fallback to local grounded mode: {exc})",
                answered=True,
                mode="local-fallback",
                confidence=top_confidence,
                relevant_chunks=retrieved,
                top_k=top_k,
            )

    local_ans = _local_grounded_answer(question, retrieved)
    return _build_response(
        document_id=analysis.document_id,
        question=question,
        answer=local_ans,
        answered=True,
        mode="local",
        confidence=top_confidence,
        relevant_chunks=retrieved,
        top_k=top_k,
    )
