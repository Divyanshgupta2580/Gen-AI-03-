from __future__ import annotations

import asyncio

from app.analyzer import analyze_document
from app.chunker import chunk_segments
from app.parser import parse_document
from app.qa_engine import answer_question
from app.retriever import HybridRetriever


SAMPLE_DOC = b"""# Company Benefits Guide

## Paid Time Off
Full-time employees receive 22 days of paid time off (PTO) annually, accruing monthly from the start date. Unused PTO up to 5 days may carry over into the next calendar year.

## Equipment Stipend
Each new hire is granted a one-time $1,500 home office stipend to purchase a monitor, ergonomic chair, or desk. Receipts must be submitted within 60 days.

## Incident Response
Security incidents must be reported to security@acme.example within 1 hour of discovery. Do not attempt to delete logs during an active investigation.
"""


def _build_fixture():
    segments, ftype, pages = parse_document("benefits.md", SAMPLE_DOC)
    chunks, full_text = chunk_segments(segments, "doc-benefits", "benefits.md", chunk_size=350, chunk_overlap=60)
    analysis = analyze_document("doc-benefits", "benefits.md", ftype, pages, chunks, full_text)
    retriever = HybridRetriever(chunks)
    return analysis, retriever, chunks


def test_whole_document_analysis_captures_all_sections_and_topics():
    analysis, _, chunks = _build_fixture()
    assert analysis.total_chunks == len(chunks)
    assert "Paid Time Off" in analysis.sections
    assert "Equipment Stipend" in analysis.sections
    assert "Incident Response" in analysis.sections
    assert len(analysis.key_topics) > 0
    assert len(analysis.summary) > 40


def test_relevant_question_returns_grounded_answer_and_exact_chunk():
    analysis, retriever, _ = _build_fixture()
    resp = asyncio.run(
        answer_question(
            question="How much is the home office equipment stipend?",
            retriever=retriever,
            analysis=analysis,
            top_k=3,
            min_score=0.10,
        )
    )
    assert resp.answered is True
    assert "1,500" in resp.answer
    assert len(resp.relevant_chunks) >= 1
    top_chunk = resp.relevant_chunks[0]
    assert "$1,500" in top_chunk.chunk.text
    assert f"[{top_chunk.chunk.chunk_id}]" in resp.answer
    assert resp.metrics.hits >= 1
    assert resp.metrics.hit_rate == 1.0
    assert resp.metrics.rrs == 1.0
    assert resp.metrics.correctness > 0.5
    assert resp.metrics.groundedness > 0.8


def test_unrelated_question_is_rejected_with_no_chunks():
    analysis, retriever, _ = _build_fixture()
    resp = asyncio.run(
        answer_question(
            question="What is the boiling point of liquid nitrogen on Mars?",
            retriever=retriever,
            analysis=analysis,
            top_k=3,
            min_score=0.10,
        )
    )
    assert resp.answered is False
    assert resp.relevant_chunks == []
    assert "could not find relevant information" in resp.answer.lower()
    assert resp.metrics.hits == 0
    assert resp.metrics.rrs == 0.0
    assert resp.metrics.correctness == 0.0
    assert resp.metrics.groundedness == 0.0


def test_overview_question_returns_whole_doc_summary_and_chunks():
    analysis, retriever, _ = _build_fixture()
    resp = asyncio.run(
        answer_question(
            question="Summarize the whole document",
            retriever=retriever,
            analysis=analysis,
            top_k=3,
        )
    )
    assert resp.answered is True
    assert resp.mode == "whole-document-analysis"
    assert len(resp.relevant_chunks) >= 1
