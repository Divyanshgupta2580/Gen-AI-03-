from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.analyzer import analyze_document
from app.chunker import chunk_segments
from app.models import (
    ChatRequest,
    ChatResponse,
    Chunk,
    DocumentAnalysis,
    DocumentListItem,
)
from app.parser import SUPPORTED_EXTENSIONS, parse_document
from app.qa_engine import answer_question
from app.retriever import HybridRetriever

load_dotenv()

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@dataclass
class IndexedDocument:
    analysis: DocumentAnalysis
    chunks: list[Chunk]
    full_text: str
    retriever: HybridRetriever


class DocumentStore:
    def __init__(self) -> None:
        self._docs: dict[str, IndexedDocument] = {}

    def add(self, doc: IndexedDocument) -> None:
        self._docs[doc.analysis.document_id] = doc

    def get(self, document_id: str) -> IndexedDocument:
        doc = self._docs.get(document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
        return doc

    def delete(self, document_id: str) -> None:
        if document_id not in self._docs:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
        del self._docs[document_id]

    def list_items(self) -> list[DocumentListItem]:
        return [
            DocumentListItem(
                document_id=d.analysis.document_id,
                filename=d.analysis.filename,
                file_type=d.analysis.file_type,
                total_chunks=d.analysis.total_chunks,
                total_words=d.analysis.total_words,
                created_at=d.analysis.created_at,
            )
            for d in reversed(list(self._docs.values()))
        ]


store = DocumentStore()
app = FastAPI(
    title="DocuChat — Whole-Document Analyzer & Grounded Q&A",
    version="1.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health() -> dict:
    return {
        "status": "ok",
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "env_providers": {
            "gemini": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
            "openai": bool(os.getenv("OPENAI_API_KEY")),
            "anthropic": bool(os.getenv("ANTHROPIC_API_KEY")),
        },
    }


@app.post("/api/documents/upload", response_model=DocumentAnalysis)
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Form(default=900, ge=250, le=3000),
    chunk_overlap: int = Form(default=180, ge=0, le=600),
) -> DocumentAnalysis:
    safe_name = Path(file.filename or "document.txt").name
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    try:
        segments, file_type, total_pages = parse_document(safe_name, data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    doc_id = uuid.uuid4().hex[:12]
    chunks, full_text = chunk_segments(
        segments=segments,
        document_id=doc_id,
        filename=safe_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise HTTPException(status_code=400, detail="Document produced no indexable chunks.")

    analysis = analyze_document(
        document_id=doc_id,
        filename=safe_name,
        file_type=file_type,
        total_pages=total_pages,
        chunks=chunks,
        full_text=full_text,
    )
    retriever = HybridRetriever(chunks)
    store.add(IndexedDocument(analysis=analysis, chunks=chunks, full_text=full_text, retriever=retriever))
    return analysis


@app.get("/api/documents", response_model=list[DocumentListItem])
async def list_documents() -> list[DocumentListItem]:
    return store.list_items()


@app.get("/api/documents/{document_id}", response_model=DocumentAnalysis)
async def get_document_analysis(document_id: str) -> DocumentAnalysis:
    return store.get(document_id).analysis


@app.get("/api/documents/{document_id}/chunks", response_model=list[Chunk])
async def get_document_chunks(
    document_id: str,
    q: str | None = Query(default=None, description="Optional substring filter"),
) -> list[Chunk]:
    doc = store.get(document_id)
    if not q:
        return doc.chunks
    needle = q.lower().strip()
    return [c for c in doc.chunks if needle in c.text.lower() or (c.section and needle in c.section.lower())]


@app.delete("/api/documents/{document_id}")
async def delete_document(document_id: str) -> dict:
    store.delete(document_id)
    return {"deleted": document_id}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    doc = store.get(request.document_id)
    return await answer_question(
        question=request.question,
        retriever=doc.retriever,
        analysis=doc.analysis,
        top_k=request.top_k,
        min_score=request.min_score,
        llm_provider=request.llm_provider,
        llm_api_key=request.llm_api_key,
        llm_model=request.llm_model,
    )
