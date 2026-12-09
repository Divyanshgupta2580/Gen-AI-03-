# DocuChat — Whole-Document Analyzer & Grounded Q&A Chatbot

DocuChat indexes an entire uploaded document (`.pdf`, `.docx`, `.txt`, `.md`, `.csv`, `.json`) into citable, overlapping chunks, performs whole-document analysis (sections, key topics, summary), and answers questions **strictly from the document** — always returning the **exact relevant supporting chunks**.

## Features

- **Whole-Document Analysis**: Extracts word/page/chunk counts, sections, TF-IDF key topics, and an across-the-document summary.
- **Hybrid Retrieval**: Combines BM25 lexical matching, TF-IDF n-gram cosine similarity, and query-term coverage over all chunks.
- **Relevant Answers Only**: Enforces a relevance threshold and term-match gate; out-of-scope questions are refused rather than hallucinated.
- **Exact Chunk Proof**: Every answer includes inline citations (`[C1]`, `[C2]`) and displays the verbatim supporting chunks, page/section metadata, relevance scores, and highlighted matched terms.
- **Zero-API-Key Local Mode + Optional LLM Mode**: Works out-of-the-box locally, with optional support for Gemini, OpenAI, Anthropic, or Ollama.

## Quick Start

```bash
uv run uvicorn app.main:app --reload --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Running Tests

```bash
uv run pytest -v
```
