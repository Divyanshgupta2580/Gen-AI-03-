from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.analyzer import analyze_document
from app.chunker import chunk_segments
from app.models import ChatRequest, ChatResponse, Chunk, DocumentAnalysis
from app.parser import parse_document
from app.qa_engine import answer_question
from app.retriever import HybridRetriever

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@dataclass
class IndexedDocument:
    analysis: DocumentAnalysis
    chunks: list[Chunk]
    retriever: HybridRetriever


DOCUMENTS: dict[str, IndexedDocument] = {}

app = FastAPI(title="DocuChat", version="1.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _get_doc(document_id: str) -> IndexedDocument:
    doc = DOCUMENTS.get(document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
    return doc


@app.get("/")
def root() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/documents/upload", response_model=DocumentAnalysis)
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Form(default=900, ge=250, le=3000),
    chunk_overlap: int = Form(default=180, ge=0, le=600),
) -> DocumentAnalysis:
    safe_name = Path(file.filename or "document.txt").name
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 25 MB limit.")

    try:
        segments, file_type, total_pages = parse_document(safe_name, data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    doc_id = uuid.uuid4().hex[:12]
    chunks, full_text = chunk_segments(segments, doc_id, safe_name, chunk_size, chunk_overlap)
    if not chunks:
        raise HTTPException(status_code=400, detail="Document produced no indexable chunks.")

    analysis = analyze_document(doc_id, safe_name, file_type, total_pages, chunks, full_text)
    DOCUMENTS[doc_id] = IndexedDocument(analysis=analysis, chunks=chunks, retriever=HybridRetriever(chunks))
    return analysis


@app.get("/api/documents")
def list_documents() -> list[dict]:
    return [
        {
            "document_id": d.analysis.document_id,
            "filename": d.analysis.filename,
            "file_type": d.analysis.file_type,
            "total_chunks": d.analysis.total_chunks,
            "total_words": d.analysis.total_words,
        }
        for d in reversed(list(DOCUMENTS.values()))
    ]


@app.get("/api/documents/{document_id}", response_model=DocumentAnalysis)
def get_document_analysis(document_id: str) -> DocumentAnalysis:
    return _get_doc(document_id).analysis


@app.get("/api/documents/{document_id}/chunks", response_model=list[Chunk])
def get_document_chunks(document_id: str, q: str | None = Query(default=None)) -> list[Chunk]:
    chunks = _get_doc(document_id).chunks
    if not q:
        return chunks
    needle = q.lower().strip()
    return [c for c in chunks if needle in c.text.lower() or (c.section and needle in c.section.lower())]


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str) -> dict[str, str]:
    _get_doc(document_id)
    del DOCUMENTS[document_id]
    return {"deleted": document_id}


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    doc = _get_doc(request.document_id)
    return answer_question(
        question=request.question,
        retriever=doc.retriever,
        analysis=doc.analysis,
        top_k=request.top_k,
        min_score=request.min_score,
    )
