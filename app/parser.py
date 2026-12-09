from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

from app.models import PageSegment

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown", ".csv", ".json"}


def _normalize_text(text: str) -> str:
    """Normalize line endings and collapse excessive blank lines while preserving paragraphs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_pdf(data: bytes) -> tuple[list[PageSegment], int]:
    reader = PdfReader(io.BytesIO(data))
    total_pages = len(reader.pages)
    segments: list[PageSegment] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = _normalize_text(raw)
        if cleaned:
            segments.append(PageSegment(page_number=idx, section=f"Page {idx}", text=cleaned))
    if not segments:
        raise ValueError(
            "No extractable text found in PDF. If this is a scanned PDF, please run OCR first."
        )
    return segments, total_pages


def _parse_docx(data: bytes) -> list[PageSegment]:
    doc = DocxDocument(io.BytesIO(data))
    segments: list[PageSegment] = []
    current_section = "Document Body"
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            text = _normalize_text("\n\n".join(buffer))
            if text:
                segments.append(PageSegment(section=current_section, text=text))
            buffer.clear()

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if style_name.startswith("heading"):
            flush()
            current_section = text
            buffer.append(text)
        else:
            buffer.append(text)

    for table in doc.tables:
        rows = []
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            buffer.append("\n".join(rows))

    flush()
    if not segments:
        raise ValueError("No extractable text found in DOCX file.")
    return segments


def _parse_markdown_or_text(data: bytes) -> list[PageSegment]:
    try:
        raw = data.decode("utf-8")
    except UnicodeDecodeError:
        raw = data.decode("latin-1", errors="replace")

    normalized = _normalize_text(raw)
    if not normalized:
        raise ValueError("The uploaded text file is empty.")

    heading_pattern = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
    matches = list(heading_pattern.finditer(normalized))
    if not matches:
        return [PageSegment(section="Document Body", text=normalized)]

    segments: list[PageSegment] = []
    if matches[0].start() > 0:
        preamble = normalized[: matches[0].start()].strip()
        if preamble:
            segments.append(PageSegment(section="Introduction", text=preamble))

    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(normalized)
        section_title = match.group(2).strip()
        section_text = normalized[start:end].strip()
        if section_text:
            segments.append(PageSegment(section=section_title, text=section_text))

    return segments


def _parse_csv(data: bytes) -> list[PageSegment]:
    try:
        raw = data.decode("utf-8")
    except UnicodeDecodeError:
        raw = data.decode("latin-1", errors="replace")

    reader = csv.reader(io.StringIO(raw))
    rows = list(reader)
    if not rows:
        raise ValueError("The uploaded CSV file is empty.")

    headers = rows[0]
    lines: list[str] = []
    for row_idx, row in enumerate(rows[1:], start=1):
        pairs = [
            f"{headers[i].strip() if i < len(headers) else f'col_{i}'}: {val.strip()}"
            for i, val in enumerate(row)
            if val.strip()
        ]
        if pairs:
            lines.append(f"Row {row_idx}: " + "; ".join(pairs))

    if not lines:
        lines = [", ".join(headers)]
    return [PageSegment(section="CSV Data", text="\n".join(lines))]


def _parse_json(data: bytes) -> list[PageSegment]:
    try:
        parsed = json.loads(data.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid JSON file: {exc}") from exc

    formatted = json.dumps(parsed, indent=2, ensure_ascii=False)
    if not formatted.strip():
        raise ValueError("The uploaded JSON file is empty.")
    return [PageSegment(section="JSON Content", text=formatted)]


def parse_document(filename: str, data: bytes) -> tuple[list[PageSegment], str, int | None]:
    """Parse raw file bytes into structured PageSegments.

    Returns:
        (segments, file_type, total_pages)
    """
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext}'. Supported formats: {supported}")

    if not data:
        raise ValueError("Uploaded file is empty.")

    if ext == ".pdf":
        segments, total_pages = _parse_pdf(data)
        return segments, "pdf", total_pages
    if ext == ".docx":
        return _parse_docx(data), "docx", None
    if ext in {".txt", ".md", ".markdown"}:
        return _parse_markdown_or_text(data), ext.lstrip("."), None
    if ext == ".csv":
        return _parse_csv(data), "csv", None
    return _parse_json(data), "json", None
