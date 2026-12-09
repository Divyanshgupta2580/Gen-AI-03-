from __future__ import annotations

from pydantic import BaseModel, Field


class PageSegment(BaseModel):
    """A parsed segment of a document with optional page and section metadata."""

    page_number: int | None = None
    section: str | None = None
    text: str


class Chunk(BaseModel):
    """An indexed, citable chunk of the document."""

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
    """A chunk returned by the retriever with relevance scores."""

    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    tfidf_score: float = 0.0
    matched_terms: list[str] = Field(default_factory=list)


class DocumentAnalysis(BaseModel):
    """Whole-document analysis summary and structural metadata."""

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


class ChatRequest(BaseModel):
    """Question request scoped to an uploaded document."""

    document_id: str
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)
    min_score: float = Field(default=0.10, ge=0.0, le=1.0)
    llm_provider: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None


class AnswerMetrics(BaseModel):
    """Per-question RAG evaluation metrics."""

    hits: int = 0
    top_k: int = 4
    hit_rate: float = 0.0
    rrs: float = 0.0
    correctness: float = 0.0
    groundedness: float = 0.0


class ChatResponse(BaseModel):
    """Grounded answer with the exact relevant chunks from the document."""

    document_id: str
    question: str
    answer: str
    answered: bool
    mode: str
    confidence: float
    metrics: AnswerMetrics = Field(default_factory=AnswerMetrics)
    relevant_chunks: list[RetrievedChunk] = Field(default_factory=list)


class DocumentListItem(BaseModel):
    """Lightweight summary of an indexed document."""

    document_id: str
    filename: str
    file_type: str
    total_chunks: int
    total_words: int
    created_at: str
