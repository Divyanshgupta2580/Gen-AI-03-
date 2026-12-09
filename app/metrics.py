from __future__ import annotations

import re

from app.models import AnswerMetrics, RetrievedChunk
from app.retriever import tokenize


def compute_answer_metrics(
    question: str,
    answer: str,
    answered: bool,
    relevant_chunks: list[RetrievedChunk],
    top_k: int,
) -> AnswerMetrics:
    """Compute Hits, RRS, Correctness, and Groundedness for a single Q&A turn."""
    hits = len(relevant_chunks)
    hit_rate = 1.0 if hits > 0 else 0.0

    if not answered or hits == 0:
        return AnswerMetrics(
            hits=hits,
            top_k=top_k,
            hit_rate=hit_rate,
            rrs=0.0,
            correctness=0.0,
            groundedness=0.0,
        )

    # 1. RRS (Reciprocal Rank Score): 1 / rank of first cited or content-supporting chunk
    cited_ids = re.findall(r"\[(C\d+)\]", answer)
    chunk_ids = [rc.chunk.chunk_id for rc in relevant_chunks]
    chunk_id_set = set(chunk_ids)

    clean_answer = re.sub(r"\[C\d+\]", "", answer).strip()
    ans_tokens = set(tokenize(clean_answer, drop_stopwords=True))

    first_rank: int | None = None
    for rank_idx, rc in enumerate(relevant_chunks, start=1):
        if cited_ids and rc.chunk.chunk_id in cited_ids:
            first_rank = rank_idx
            break
        chunk_tokens = set(tokenize(rc.chunk.text, drop_stopwords=True))
        if ans_tokens and len(ans_tokens & chunk_tokens) > 0:
            first_rank = rank_idx
            break

    rrs = round(1.0 / first_rank, 4) if first_rank is not None else 0.0

    # 2. Groundedness: fraction of answer content tokens supported by retrieved chunks + valid citations
    combined_ctx_tokens: set[str] = set()
    for rc in relevant_chunks:
        combined_ctx_tokens.update(tokenize(rc.chunk.text, drop_stopwords=True))

    if ans_tokens:
        token_support = len(ans_tokens & combined_ctx_tokens) / len(ans_tokens)
    else:
        token_support = 0.0

    if cited_ids:
        valid_cites = sum(1 for cid in cited_ids if cid in chunk_id_set)
        citation_validity = valid_cites / len(cited_ids)
    else:
        citation_validity = 1.0

    groundedness = round(min(1.0, 0.85 * token_support + 0.15 * citation_validity), 4)

    # 3. Correctness: question-to-answer term alignment + retrieval strength + groundedness
    q_tokens = set(tokenize(question, drop_stopwords=True))
    q_coverage = (len(q_tokens & ans_tokens) / len(q_tokens)) if q_tokens else 1.0
    top_score = relevant_chunks[0].score
    evidence_strength = min(1.0, top_score * 1.35)

    correctness = round(
        min(1.0, 0.45 * q_coverage + 0.35 * evidence_strength + 0.20 * groundedness),
        4,
    )

    return AnswerMetrics(
        hits=hits,
        top_k=top_k,
        hit_rate=hit_rate,
        rrs=rrs,
        correctness=correctness,
        groundedness=groundedness,
    )
