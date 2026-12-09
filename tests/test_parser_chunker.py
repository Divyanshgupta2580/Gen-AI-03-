from __future__ import annotations

import io
import pytest
from docx import Document as DocxDocument

from app.chunker import chunk_segments
from app.parser import parse_document


def test_parse_markdown_preserves_sections():
    md = (
        "# Introduction\n\nWelcome to Acme Corp handbook.\n\n"
        "## Leave Policy\n\nEmployees receive 20 days of paid time off per year.\n\n"
        "## Security\n\nAll laptops must use full-disk encryption."
    ).encode("utf-8")
    segments, file_type, total_pages = parse_document("handbook.md", md)
    assert file_type == "md"
    assert total_pages is None
    assert [s.section for s in segments] == ["Introduction", "Leave Policy", "Security"]


def test_parse_docx_extracts_headings_paragraphs_and_tables():
    doc = DocxDocument()
    doc.add_heading("Overview", level=1)
    doc.add_paragraph("Project Atlas launches in Q3 2026.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Role"
    table.cell(0, 1).text = "Owner"
    table.cell(1, 0).text = "Lead"
    table.cell(1, 1).text = "Alice"

    buf = io.BytesIO()
    doc.save(buf)
    segments, file_type, _ = parse_document("atlas.docx", buf.getvalue())
    assert file_type == "docx"
    combined = "\n".join(s.text for s in segments)
    assert "Project Atlas launches in Q3 2026." in combined
    assert "Lead | Alice" in combined


def test_parse_csv_and_json():
    csv_bytes = b"name,budget\nApollo,50000\nZeus,75000\n"
    segs, ft, _ = parse_document("budgets.csv", csv_bytes)
    assert ft == "csv"
    assert "Apollo" in segs[0].text and "50000" in segs[0].text

    json_bytes = b'{"policy": "remote-first", "stipend": 1200}'
    segs_j, ft_j, _ = parse_document("config.json", json_bytes)
    assert ft_j == "json"
    assert "remote-first" in segs_j[0].text


def test_parse_rejects_unsupported_and_empty():
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_document("image.png", b"123")
    with pytest.raises(ValueError, match="empty"):
        parse_document("notes.txt", b"")


def test_chunk_segments_creates_overlapping_citable_chunks():
    long_text = "\n\n".join(
        [f"Paragraph {i}: " + ("important policy detail " * 18) for i in range(1, 8)]
    ).encode("utf-8")
    segments, _, _ = parse_document("policy.txt", long_text)
    chunks, full_text = chunk_segments(segments, "doc1", "policy.txt", chunk_size=500, chunk_overlap=100)

    assert len(chunks) > 2
    assert chunks[0].chunk_id == "C1"
    assert chunks[1].chunk_id == "C2"
    assert all(len(c.text) <= 550 for c in chunks)
    assert "Paragraph 1" in full_text and "Paragraph 7" in full_text
