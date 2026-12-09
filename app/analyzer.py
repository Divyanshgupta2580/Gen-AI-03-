from __future__ import annotations

import re
from datetime import datetime, timezone

from sklearn.feature_extraction.text import TfidfVectorizer

from app.models import Chunk, DocumentAnalysis

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "this", "that", "these", "those", "it", "its",
    "they", "them", "their", "we", "our", "you", "your", "he", "she", "his", "her",
    "which", "who", "whom", "what", "when", "where", "why", "how", "not", "no",
    "so", "than", "too", "very", "just", "also", "into", "over", "after", "before",
    "between", "under", "above", "all", "each", "more", "most", "other", "some",
    "such", "only", "own", "same", "then", "there", "here", "about", "up", "out",
}


def _extract_key_topics(chunks: list[Chunk], top_n: int = 8) -> list[str]:
    """Extract top keyphrases/topics across the whole document using TF-IDF."""
    texts = [c.text for c in chunks if c.text.strip()]
    if not texts:
        return []
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=200,
            token_pattern=r"(?u)\b[A-Za-z][A-Za-z0-9\-]{2,}\b",
        )
        matrix = vectorizer.fit_transform(texts)
        scores = matrix.mean(axis=0).A1
        terms = vectorizer.get_feature_names_out()
        ranked = sorted(zip(terms, scores), key=lambda x: x[1], reverse=True)

        selected: list[str] = []
        for term, _ in ranked:
            lower = term.lower()
            if lower in _STOPWORDS:
                continue
            # Avoid redundant single words already covered by a selected bigram or vice versa
            if any(lower in existing or existing in lower for existing in selected):
                continue
            selected.append(term)
            if len(selected) >= top_n:
                break
        return selected
    except ValueError:
        return []


def _summarize_whole_document(chunks: list[Chunk], max_sentences: int = 5) -> str:
    """Build an extractive summary covering the whole document (beginning, middle, end)."""
    if not chunks:
        return "No content available to summarize."

    # Sample evenly across the whole document so every part is represented
    total = len(chunks)
    if total <= max_sentences:
        chosen_indices = list(range(total))
    else:
        step = (total - 1) / (max_sentences - 1)
        chosen_indices = sorted({round(i * step) for i in range(max_sentences)})

    summary_sentences: list[str] = []
    seen: set[str] = set()

    for idx in chosen_indices:
        chunk = chunks[idx]
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", chunk.text.replace("\n", " "))
            if len(s.strip()) > 30
        ]
        if not sentences:
            snippet = chunk.text.replace("\n", " ").strip()[:220]
            if snippet and snippet not in seen:
                seen.add(snippet)
                summary_sentences.append(f"[{chunk.chunk_id}] {snippet}...")
            continue

        # Pick the most informative sentence in this chunk (longest reasonable sentence)
        best = max(sentences[:5], key=lambda s: min(len(s), 260))
        if best not in seen:
            seen.add(best)
            summary_sentences.append(f"[{chunk.chunk_id}] {best}")

    return " ".join(summary_sentences) if summary_sentences else chunks[0].text[:300]


def analyze_document(
    document_id: str,
    filename: str,
    file_type: str,
    total_pages: int | None,
    chunks: list[Chunk],
    full_text: str,
) -> DocumentAnalysis:
    """Analyze the entire document and return structural metadata, topics, and summary."""
    sections: list[str] = []
    seen_sections: set[str] = set()
    for chunk in chunks:
        if chunk.section and chunk.section not in seen_sections:
            seen_sections.add(chunk.section)
            sections.append(chunk.section)

    key_topics = _extract_key_topics(chunks, top_n=8)
    summary = _summarize_whole_document(chunks, max_sentences=5)

    return DocumentAnalysis(
        document_id=document_id,
        filename=filename,
        file_type=file_type,
        total_pages=total_pages,
        total_chars=len(full_text),
        total_words=len(full_text.split()),
        total_chunks=len(chunks),
        sections=sections,
        key_topics=key_topics,
        summary=summary,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
