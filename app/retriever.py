from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.models import Chunk, RetrievedChunk

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "this", "that", "these", "those", "it", "its",
    "they", "them", "their", "we", "our", "you", "your", "he", "she", "his", "her",
    "which", "who", "whom", "what", "when", "where", "why", "how", "not", "no",
    "so", "than", "too", "very", "just", "also", "into", "about", "tell", "me",
    "please", "explain", "describe", "give", "find", "show", "does", "document",
    "say", "says", "mentioned", "according",
}


def tokenize(text: str, drop_stopwords: bool = False) -> list[str]:
    """Lowercase alphanumeric tokenizer."""
    tokens = re.findall(r"[a-z0-9]+(?:['\-][a-z0-9]+)*", text.lower())
    if drop_stopwords:
        filtered = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
        return filtered if filtered else [t for t in tokens if len(t) > 1]
    return tokens


class HybridRetriever:
    """Combines BM25 lexical matching and TF-IDF n-gram cosine similarity over all chunks."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._tokenized_corpus = [tokenize(c.text, drop_stopwords=False) for c in chunks]
        self._chunk_token_sets = [set(toks) for toks in self._tokenized_corpus]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if chunks else None

        self._tfidf_vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix = None
        if chunks:
            try:
                self._tfidf_vectorizer = TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-]*\b",
                )
                self._tfidf_matrix = self._tfidf_vectorizer.fit_transform([c.text for c in chunks])
            except ValueError:
                self._tfidf_vectorizer = None
                self._tfidf_matrix = None

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.10,
    ) -> list[RetrievedChunk]:
        """Return only chunks that genuinely match the query above `min_score`."""
        if not self.chunks or not query.strip():
            return []

        query_terms = tokenize(query, drop_stopwords=True)
        if not query_terms:
            return []
        query_term_set = set(query_terms)

        bm25_scores = (
            self._bm25.get_scores(query_terms)
            if self._bm25 is not None
            else np.zeros(len(self.chunks))
        )

        if self._tfidf_vectorizer is not None and self._tfidf_matrix is not None:
            q_vec = self._tfidf_vectorizer.transform([query])
            tfidf_scores = cosine_similarity(q_vec, self._tfidf_matrix).flatten()
        else:
            tfidf_scores = np.zeros(len(self.chunks))

        results: list[RetrievedChunk] = []
        for idx, chunk in enumerate(self.chunks):
            chunk_tokens = self._chunk_token_sets[idx]
            matched = sorted(
                t for t in query_term_set
                if t in chunk_tokens or any(ct.startswith(t) or t.startswith(ct) for ct in chunk_tokens if len(ct) > 3 and len(t) > 3)
            )
            term_coverage = len(matched) / len(query_term_set)

            raw_bm25 = max(0.0, float(bm25_scores[idx]))
            bm25_norm = raw_bm25 / (raw_bm25 + 2.0) if raw_bm25 > 0 else 0.0
            tfidf_val = max(0.0, float(tfidf_scores[idx]))

            combined = 0.45 * bm25_norm + 0.35 * tfidf_val + 0.20 * term_coverage

            # Gate out chunks with zero term match AND near-zero TF-IDF similarity
            if not matched and tfidf_val < 0.08:
                continue
            if combined < min_score:
                continue

            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=round(combined, 4),
                    bm25_score=round(bm25_norm, 4),
                    tfidf_score=round(tfidf_val, 4),
                    matched_terms=matched,
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]
