from __future__ import annotations

from pydantic import BaseModel, Field


class PageSegment(BaseModel):
    page_number: int | None = None
    section: str | None = None
    text: str


class Chunk(BaseModel):
    chunk_id: str
    index: int
    document_id: str
    filename: str
    page_number: int | None = None
    section: str | None = None
    text: str
    char_start: int
    char_end: int
    word_count: int


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    tfidf_score: float = 0.0
    matched_terms: list[str] = Field(default_factory=list)


class DocumentAnalysis(BaseModel):
    document_id: str
    filename: str
    file_type: str
    total_pages: int | None = None
    total_chars: int
    total_words: int
    total_chunks: int
    sections: list[str] = Field(default_factory=list)
    key_topics: list[str] = Field(default_factory=list)
    summary: str
    created_at: str


class AnswerMetrics(BaseModel):
    hits: int = 0
    top_k: int = 4
    hit_rate: float = 0.0
    rrs: float = 0.0
    correctness: float = 0.0
    groundedness: float = 0.0


class ChatRequest(BaseModel):
    document_id: str
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)
    min_score: float = Field(default=0.10, ge=0.0, le=1.0)


class ChatResponse(BaseModel):
    document_id: str
    question: str
    answer: str
    answered: bool
    confidence: float
    metrics: AnswerMetrics = Field(default_factory=AnswerMetrics)
    relevant_chunks: list[RetrievedChunk] = Field(default_factory=list)
