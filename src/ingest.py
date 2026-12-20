"""PDF ingestion, Markdown table extraction, chunking, and embedding index builder.

Usage:
    python -m src.ingest
    python -m src.ingest --force
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import fitz  # PyMuPDF
import numpy as np
import pdfplumber
import tiktoken
from openai import OpenAI

from src.config import (
    CHUNK_MAX_TOKENS,
    CHUNK_MIN_TOKENS,
    CHUNK_OVERLAP_TOKENS,
    CHUNK_TARGET_TOKENS,
    CHUNKS_PATH,
    EMBEDDINGS_PATH,
    INDEX_DIR,
    RAW_DIR,
    ConfigError,
    Settings,
    check_required_pdfs,
    convert_usd_to_inr,
    estimate_cost_usd,
    load_settings,
    parse_pdf_metadata,
)

EMBEDDING_BATCH_SIZE = 64


@dataclass
class TextBlock:
    """A logical block (prose paragraph or Markdown table) extracted from one PDF page."""

    text: str
    is_table: bool = False


def get_tokenizer(model_name: str) -> tiktoken.Encoding:
    """Return a tiktoken encoder, falling back to cl100k_base."""
    try:
        return tiktoken.encoding_for_model(model_name)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str, encoder: tiktoken.Encoding) -> int:
    """Count tokens in text using the provided tokenizer."""
    return len(encoder.encode(text, disallowed_special=()))


def _clean_cell(cell: object) -> str:
    if cell is None:
        return ""
    cleaned = str(cell).replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    return " ".join(cleaned.split())


def table_to_markdown(rows: Sequence[Sequence[object]]) -> str:
    """Convert a 2D table extracted by pdfplumber into Markdown table rows."""
    cleaned_rows: List[List[str]] = []
    for row in rows:
        if not row:
            continue
        cells = [_clean_cell(c) for c in row]
        if any(cells):
            cleaned_rows.append(cells)

    if not cleaned_rows:
        return ""

    num_cols = max(len(r) for r in cleaned_rows)
    padded_rows = [r + [""] * (num_cols - len(r)) for r in cleaned_rows]

    header = "| " + " | ".join(padded_rows[0]) + " |"
    separator = "| " + " | ".join(["---"] * num_cols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded_rows[1:]]
    return "\n".join([header, separator, *body])


def _bbox_overlaps(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
    margin: float = 2.0,
) -> bool:
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    return not (
        ax1 < bx0 + margin
        or ax0 > bx1 - margin
        or ay1 < by0 + margin
        or ay0 > by1 - margin
    )


def _split_prose_into_paragraphs(text: str) -> List[str]:
    """Split extracted prose text into clean non-empty paragraphs."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs: List[str] = []
    for raw_para in normalized.split("\n\n"):
        lines = [" ".join(line.split()) for line in raw_para.splitlines() if line.strip()]
        if lines:
            paragraphs.append("\n".join(lines))
    return paragraphs


def extract_page_blocks(
    fitz_page: fitz.Page,
    plumber_page: pdfplumber.page.Page,
    extract_tables: bool,
) -> List[TextBlock]:
    """Extract ordered prose and Markdown table blocks from a single PDF page."""
    if not extract_tables:
        raw_text = fitz_page.get_text("text") or ""
        return [TextBlock(text=p, is_table=False) for p in _split_prose_into_paragraphs(raw_text)]

    found_tables = plumber_page.find_tables(
        table_settings={
            "vertical_strategy": "lines",
            "horizontal_strategy": "lines",
        }
    )
    # Fallback to text strategy when CIS tables do not have crisp line borders
    if not found_tables:
        found_tables = plumber_page.find_tables()

    table_items: List[Tuple[float, Tuple[float, float, float, float], str]] = []
    for tbl in found_tables:
        bbox = tbl.bbox  # (x0, top, x1, bottom)
        rows = tbl.extract()
        md = table_to_markdown(rows) if rows else ""
        if md:
            table_items.append((bbox[1], bbox, md))

    table_bboxes = [item[1] for item in table_items]

    # Use PyMuPDF text blocks outside detected table bboxes to prevent duplication
    positioned_blocks: List[Tuple[float, TextBlock]] = []
    for blk in fitz_page.get_text("blocks"):
        # blk = (x0, y0, x1, y1, text, block_no, block_type)
        if blk[6] != 0:  # skip non-text blocks (images)
            continue
        blk_bbox = (float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3]))
        if any(_bbox_overlaps(blk_bbox, tb) for tb in table_bboxes):
            continue
        for para in _split_prose_into_paragraphs(blk[4]):
            positioned_blocks.append((blk_bbox[1], TextBlock(text=para, is_table=False)))

    for y_top, _bbox, md in table_items:
        positioned_blocks.append((y_top, TextBlock(text=md, is_table=True)))

    positioned_blocks.sort(key=lambda item: item[0])
    return [block for _y, block in positioned_blocks]


def _split_long_table(
    table_md: str,
    encoder: tiktoken.Encoding,
    max_tokens: int = CHUNK_MAX_TOKENS,
) -> List[str]:
    """Split an oversized Markdown table by row while repeating the header."""
    lines = [line for line in table_md.splitlines() if line.strip()]
    if len(lines) <= 2:
        return _split_long_text(table_md, encoder, max_tokens=max_tokens)

    header_lines = lines[:2]
    data_rows = lines[2:]
    header_text = "\n".join(header_lines)
    header_tokens = count_tokens(header_text, encoder)

    if header_tokens >= max_tokens - 20:
        return _split_long_text(table_md, encoder, max_tokens=max_tokens)

    parts: List[str] = []
    current_rows: List[str] = []
    current_tokens = header_tokens

    for row in data_rows:
        row_tokens = count_tokens(row, encoder) + 1
        if current_rows and current_tokens + row_tokens > max_tokens:
            parts.append("\n".join(header_lines + current_rows))
            current_rows = []
            current_tokens = header_tokens
        current_rows.append(row)
        current_tokens += row_tokens

    if current_rows:
        parts.append("\n".join(header_lines + current_rows))
    return parts


def _split_long_text(
    text: str,
    encoder: tiktoken.Encoding,
    max_tokens: int = CHUNK_MAX_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> List[str]:
    """Split oversized prose text by token window with overlap."""
    tokens = encoder.encode(text, disallowed_special=())
    if len(tokens) <= max_tokens:
        return [text]

    step = max(1, max_tokens - overlap_tokens)
    pieces: List[str] = []
    start = 0
    while start < len(tokens):
        end = min(len(tokens), start + max_tokens)
        piece = encoder.decode(tokens[start:end]).strip()
        if piece:
            pieces.append(piece)
        if end >= len(tokens):
            break
        start += step
    return pieces


def _tail_overlap_text(
    text: str,
    encoder: tiktoken.Encoding,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> str:
    """Return roughly the last overlap_tokens from text for chunk continuity."""
    tokens = encoder.encode(text, disallowed_special=())
    if len(tokens) <= overlap_tokens:
        return text.strip()
    return encoder.decode(tokens[-overlap_tokens:]).strip()


def chunk_page_blocks(
    blocks: Sequence[TextBlock],
    encoder: tiktoken.Encoding,
    min_tokens: int = CHUNK_MIN_TOKENS,
    target_tokens: int = CHUNK_TARGET_TOKENS,
    max_tokens: int = CHUNK_MAX_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> List[Tuple[str, bool, int]]:
    """Group page blocks into 500-700 token chunks with 80-token overlap.

    Keeps Markdown tables intact whenever a table fits within max_tokens.
    Returns a list of (chunk_text, has_table, token_count).
    """
    expanded: List[Tuple[TextBlock, bool]] = []
    # bool indicates whether block is a continuation of a split oversized table
    for block in blocks:
        blk_tokens = count_tokens(block.text, encoder)
        if blk_tokens <= max_tokens:
            expanded.append((block, False))
        elif block.is_table:
            sub_tables = _split_long_table(block.text, encoder, max_tokens=max_tokens)
            for idx, part in enumerate(sub_tables):
                expanded.append((TextBlock(text=part, is_table=True), idx > 0))
        else:
            for part in _split_long_text(
                block.text, encoder, max_tokens=max_tokens, overlap_tokens=overlap_tokens
            ):
                expanded.append((TextBlock(text=part, is_table=False), False))

    chunks: List[Tuple[str, bool, int]] = []
    current_parts: List[str] = []
    current_has_table = False
    current_tokens = 0
    previous_full_text = ""

    def flush(add_overlap_next: bool = True) -> None:
        nonlocal current_parts, current_has_table, current_tokens, previous_full_text
        if not current_parts:
            return
        chunk_text = "\n\n".join(current_parts).strip()
        tok_count = count_tokens(chunk_text, encoder)
        chunks.append((chunk_text, current_has_table, tok_count))
        previous_full_text = chunk_text if add_overlap_next else ""
        current_parts = []
        current_has_table = False
        current_tokens = 0

    for block, is_table_continuation in expanded:
        blk_text = block.text.strip()
        if not blk_text:
            continue
        blk_tokens = count_tokens(blk_text, encoder)

        # Avoid prepending prose overlap onto a continued table that already repeats its header
        if not current_parts and previous_full_text and not is_table_continuation:
            overlap = _tail_overlap_text(previous_full_text, encoder, overlap_tokens)
            ov_tokens = count_tokens(overlap, encoder)
            if overlap and ov_tokens + blk_tokens <= max_tokens:
                current_parts.append(overlap)
                current_tokens = ov_tokens

        would_exceed_max = current_parts and (current_tokens + blk_tokens > max_tokens)
        past_target_with_table = (
            block.is_table
            and current_parts
            and current_tokens >= min_tokens
            and current_tokens + blk_tokens > target_tokens
        )
        if would_exceed_max or past_target_with_table:
            flush(add_overlap_next=not is_table_continuation)
            if previous_full_text and not is_table_continuation:
                overlap = _tail_overlap_text(previous_full_text, encoder, overlap_tokens)
                ov_tokens = count_tokens(overlap, encoder)
                if overlap and ov_tokens + blk_tokens <= max_tokens:
                    current_parts.append(overlap)
                    current_tokens = ov_tokens

        current_parts.append(blk_text)
        current_tokens += blk_tokens
        current_has_table = current_has_table or block.is_table

    flush(add_overlap_next=False)
    return chunks


def extract_and_chunk_pdf(pdf_path: Path, encoder: tiktoken.Encoding) -> List[Dict[str, object]]:
    """Parse one PDF file page by page and return chunk records with metadata."""
    meta = parse_pdf_metadata(pdf_path.name)
    extract_tables = meta["doc_type"] == "cis"
    records: List[Dict[str, object]] = []

    with fitz.open(pdf_path) as fitz_doc, pdfplumber.open(pdf_path) as plumber_doc:
        num_pages = len(fitz_doc)
        for page_idx in range(num_pages):
            page_number = page_idx + 1
            blocks = extract_page_blocks(
                fitz_doc[page_idx],
                plumber_doc.pages[page_idx],
                extract_tables=extract_tables,
            )
            if not blocks:
                continue

            page_chunks = chunk_page_blocks(blocks, encoder)
            for chunk_idx, (chunk_text, has_table, tok_count) in enumerate(page_chunks):
                chunk_id = (
                    f"{meta['insurer']}_{meta['plan']}_{meta['doc_type']}"
                    f"_p{page_number}_c{chunk_idx}"
                )
                records.append(
                    {
                        "chunk_id": chunk_id,
                        "insurer": meta["insurer"],
                        "plan": meta["plan"],
                        "doc_type": meta["doc_type"],
                        "source_file": meta["source_file"],
                        "page_number": page_number,
                        "token_count": tok_count,
                        "has_table": has_table,
                        "text": chunk_text,
                    }
                )

    return records


def generate_embeddings(
    texts: Sequence[str],
    client: OpenAI,
    settings: Settings,
) -> Tuple[np.ndarray, int, float]:
    """Generate float32 embeddings in batches and return (matrix, total_tokens, latency_sec)."""
    vectors: List[List[float]] = []
    total_tokens = 0
    start_time = time.perf_counter()

    for i in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = list(texts[i : i + EMBEDDING_BATCH_SIZE])
        response = client.embeddings.create(model=settings.embedding_model, input=batch)
        for item in sorted(response.data, key=lambda d: d.index):
            vectors.append(item.embedding)
        if response.usage and response.usage.total_tokens:
            total_tokens += int(response.usage.total_tokens)

    latency_sec = time.perf_counter() - start_time
    matrix = np.asarray(vectors, dtype=np.float32)
    return matrix, total_tokens, latency_sec


def build_index(
    raw_dir: Path = RAW_DIR,
    index_dir: Path = INDEX_DIR,
    force: bool = False,
) -> None:
    """Validate inputs, parse PDFs, chunk text, embed, and persist the local index."""
    chunks_path = index_dir / "chunks.json"
    embeddings_path = index_dir / "embeddings.npy"

    if chunks_path.exists() and embeddings_path.exists() and not force:
        print(
            f"Index already exists at {index_dir}. "
            "Use `python -m src.ingest --force` to rebuild."
        )
        return

    pdf_paths = check_required_pdfs(raw_dir)
    settings = load_settings(require_api_key=True)
    encoder = get_tokenizer(settings.embedding_model)

    print(f"Found {len(pdf_paths)} required PDFs in {raw_dir}.")
    all_chunks: List[Dict[str, object]] = []
    for pdf_path in pdf_paths:
        print(f"  Parsing {pdf_path.name} ...")
        pdf_chunks = extract_and_chunk_pdf(pdf_path, encoder)
        table_chunks = sum(1 for c in pdf_chunks if c["has_table"])
        print(f"    -> {len(pdf_chunks)} chunks ({table_chunks} containing Markdown tables)")
        all_chunks.extend(pdf_chunks)

    if not all_chunks:
        raise RuntimeError(
            "No text could be extracted from the PDFs in data/raw/. "
            "Ensure the PDFs contain selectable text (not scanned images only)."
        )

    client_kwargs = {"api_key": settings.api_key}
    if settings.base_url:
        client_kwargs["base_url"] = settings.base_url
    client = OpenAI(**client_kwargs)

    print(
        f"Generating embeddings for {len(all_chunks)} chunks "
        f"using model '{settings.embedding_model}' ..."
    )
    texts = [str(c["text"]) for c in all_chunks]
    embeddings, total_tokens, latency_sec = generate_embeddings(texts, client, settings)

    if embeddings.shape[0] != len(all_chunks):
        raise RuntimeError(
            f"Embedding count mismatch: got {embeddings.shape[0]} vectors "
            f"for {len(all_chunks)} chunks."
        )

    index_dir.mkdir(parents=True, exist_ok=True)
    chunks_path.write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    np.save(embeddings_path, embeddings)

    cost_usd = estimate_cost_usd(
        model=settings.embedding_model,
        input_tokens=total_tokens,
        output_tokens=0,
        input_price_override=settings.embedding_price_per_1m,
    )
    cost_inr = convert_usd_to_inr(cost_usd, settings.usd_to_inr)

    print(
        f"\nIndex built successfully:\n"
        f"  Chunks file     : {chunks_path} ({len(all_chunks)} chunks)\n"
        f"  Embeddings file : {embeddings_path} (shape={embeddings.shape})\n"
        f"  Embedding tokens: {total_tokens:,}\n"
        f"  Cost            : ${cost_usd:.6f} USD (₹{cost_inr:.4f} INR @ {settings.usd_to_inr:.0f}/USD)\n"
        f"  Latency         : {latency_sec:.2f}s"
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest health insurance policy PDFs into a local NumPy + JSON index."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild chunks.json and embeddings.npy even if they already exist.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        build_index(force=args.force)
    except (FileNotFoundError, ConfigError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
