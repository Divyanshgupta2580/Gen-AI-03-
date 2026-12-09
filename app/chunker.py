from __future__ import annotations

import re

from app.models import Chunk, PageSegment


def _split_long_unit(text: str, max_chars: int) -> list[str]:
    """Split a long paragraph/sentence into pieces <= max_chars at sentence or word boundaries."""
    if len(text) <= max_chars:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces: list[str] = []
    current = ""

    for sent in sentences:
        if len(sent) > max_chars:
            if current:
                pieces.append(current.strip())
                current = ""
            words = sent.split()
            word_buf = ""
            for word in words:
                candidate = f"{word_buf} {word}".strip() if word_buf else word
                if len(candidate) <= max_chars:
                    word_buf = candidate
                else:
                    if word_buf:
                        pieces.append(word_buf)
                    word_buf = word[:max_chars] if len(word) > max_chars else word
            if word_buf:
                pieces.append(word_buf)
            continue

        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                pieces.append(current.strip())
            current = sent

    if current.strip():
        pieces.append(current.strip())
    return pieces


def chunk_segments(
    segments: list[PageSegment],
    document_id: str,
    filename: str,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> tuple[list[Chunk], str]:
    """Convert parsed PageSegments into overlapping, citable Chunks.

    Returns:
        (chunks, full_document_text)
    """
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 4)

    chunks: list[Chunk] = []
    full_parts: list[str] = []
    global_offset = 0
    chunk_idx = 0

    for seg in segments:
        seg_text = seg.text.strip()
        if not seg_text:
            continue

        if full_parts:
            full_parts.append("\n\n")
            global_offset += 2

        seg_start_global = global_offset
        full_parts.append(seg_text)
        global_offset += len(seg_text)

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", seg_text) if p.strip()]
        units: list[str] = []
        for para in paragraphs:
            units.extend(_split_long_unit(para, chunk_size))

        if not units:
            continue

        current_units: list[str] = []
        current_len = 0

        def emit_chunk(unit_list: list[str]) -> None:
            nonlocal chunk_idx
            text = "\n\n".join(unit_list).strip()
            if not text:
                return
            chunk_idx += 1
            rel_start = seg_text.find(unit_list[0])
            if rel_start == -1:
                rel_start = 0
            char_start = seg_start_global + rel_start
            char_end = min(seg_start_global + len(seg_text), char_start + len(text))
            chunks.append(
                Chunk(
                    chunk_id=f"C{chunk_idx}",
                    index=chunk_idx - 1,
                    document_id=document_id,
                    filename=filename,
                    page_number=seg.page_number,
                    section=seg.section,
                    text=text,
                    char_start=char_start,
                    char_end=char_end,
                    word_count=len(text.split()),
                )
            )

        for unit in units:
            added_len = len(unit) + (2 if current_units else 0)
            if current_units and current_len + added_len > chunk_size:
                emit_chunk(current_units)

                # Build overlap tail from the end of current_units
                overlap_units: list[str] = []
                overlap_len = 0
                for prev in reversed(current_units):
                    extra = len(prev) + (2 if overlap_units else 0)
                    if overlap_len + extra <= chunk_overlap or not overlap_units:
                        if len(prev) <= chunk_size // 2:
                            overlap_units.insert(0, prev)
                            overlap_len += extra
                        else:
                            tail = prev[-chunk_overlap:].lstrip()
                            if tail:
                                overlap_units.insert(0, tail)
                            break
                    else:
                        break
                current_units = overlap_units
                current_len = sum(len(u) for u in current_units) + max(0, 2 * (len(current_units) - 1))

            current_units.append(unit)
            current_len += len(unit) + (2 if len(current_units) > 1 else 0)

        if current_units:
            emit_chunk(current_units)

    full_text = "".join(full_parts)
    return chunks, full_text
