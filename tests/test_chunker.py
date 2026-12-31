"""Tests for src.chunker."""

import pytest

from src.chunker import TextChunk, chunk_pages
from src.pdf_loader import PDFPage


def test_short_page_becomes_single_chunk() -> None:
    pages = [PDFPage(page_number=1, text="Short summary text.")]
    chunks = chunk_pages(pages, chunk_size=100, chunk_overlap=20)

    assert chunks == [
        TextChunk(text="Short summary text.", page_number=1, chunk_index=0)
    ]


def test_preserves_page_numbers_across_pages() -> None:
    pages = [
        PDFPage(page_number=1, text="First page content. " * 10),
        PDFPage(page_number=4, text="Fourth page content."),
    ]
    chunks = chunk_pages(pages, chunk_size=80, chunk_overlap=15)

    first_page_chunks = [c for c in chunks if c.page_number == 1]
    fourth_page_chunks = [c for c in chunks if c.page_number == 4]

    assert len(first_page_chunks) > 1
    assert fourth_page_chunks == [
        TextChunk(
            text="Fourth page content.",
            page_number=4,
            chunk_index=len(first_page_chunks),
        )
    ]
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunks_overlap_between_adjacent_pieces() -> None:
    words = [f"word{i:02d}" for i in range(40)]
    pages = [PDFPage(page_number=2, text=" ".join(words))]

    chunks = chunk_pages(pages, chunk_size=60, chunk_overlap=20)

    assert len(chunks) >= 3
    assert all(c.page_number == 2 for c in chunks)

    # Confirm adjacent chunks share overlapping text.
    for prev_chunk, curr_chunk in zip(chunks, chunks[1:]):
        tail = prev_chunk.text[-10:]
        assert tail in curr_chunk.text


def test_prefers_sentence_or_word_boundary() -> None:
    text = (
        "Sentence one explains the topic clearly. "
        "Sentence two adds more helpful detail. "
        "Sentence three wraps up the example."
    )
    chunks = chunk_pages([PDFPage(page_number=1, text=text)], chunk_size=90, chunk_overlap=15)

    assert len(chunks) >= 2
    assert chunks[0].text.endswith(".")


def test_empty_or_whitespace_pages_return_no_chunks() -> None:
    pages = [PDFPage(page_number=1, text="   \n\n  ")]
    assert chunk_pages(pages) == []
    assert chunk_pages([]) == []


def test_invalid_chunk_parameters_raise() -> None:
    pages = [PDFPage(page_number=1, text="Hello world.")]

    with pytest.raises(ValueError, match="chunk_size must be greater than 0"):
        chunk_pages(pages, chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError, match="chunk_overlap cannot be negative"):
        chunk_pages(pages, chunk_size=50, chunk_overlap=-5)

    with pytest.raises(ValueError, match="chunk_overlap must be smaller than chunk_size"):
        chunk_pages(pages, chunk_size=50, chunk_overlap=50)
