"""Split PDF page text into overlapping chunks while preserving page numbers."""

from dataclasses import dataclass

from src.pdf_loader import PDFPage


@dataclass(frozen=True)
class TextChunk:
    """A piece of text taken from a single PDF page with citation metadata."""

    text: str
    page_number: int  # 1-indexed page number from the source PDF
    chunk_index: int  # 0-indexed position across all generated chunks


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into overlapping windows, preferring natural boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    pieces: list[str] = []
    start = 0
    text_length = len(cleaned)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        if end < text_length:
            # Prefer breaking at a paragraph, sentence, or word boundary
            # within the second half of the current window so chunks stay full.
            min_break = start + chunk_size // 2
            window = cleaned[start:end]
            break_pos = -1

            for separator in ("\n\n", "\n", ". ", "! ", "? ", " "):
                pos = window.rfind(separator)
                if pos != -1 and start + pos + len(separator) >= min_break:
                    break_pos = start + pos + len(separator)
                    break

            if break_pos != -1:
                end = break_pos

        chunk_text = cleaned[start:end].strip()
        if chunk_text:
            pieces.append(chunk_text)

        if end >= text_length:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return pieces


def chunk_pages(
    pages: list[PDFPage],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Convert PDF pages into overlapping TextChunk objects.

    Each chunk stays tied to a single source page so answers can cite
    accurate page numbers.

    Args:
        pages: Extracted PDFPage objects from load_pdf().
        chunk_size: Maximum target characters per chunk (must be > 0).
        chunk_overlap: Characters shared between adjacent chunks on the same page
            (must be >= 0 and < chunk_size).

    Returns:
        Ordered list of TextChunk objects with page_number and chunk_index.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    chunks: list[TextChunk] = []
    chunk_index = 0

    for page in pages:
        for piece in _split_text(page.text, chunk_size, chunk_overlap):
            chunks.append(
                TextChunk(
                    text=piece,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1

    return chunks
