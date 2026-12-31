"""Tests for src.pdf_loader."""

import io
from pathlib import Path

import pytest

from src.pdf_loader import PDFPage, load_pdf


def _escape_pdf_text(text: str) -> str:
    """Escape special PDF string characters."""
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _make_pdf_bytes(page_texts: list[str]) -> bytes:
    """Build a minimal valid PDF in memory with one text line per string."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages (placeholder, filled below)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")

    page_ids: list[int] = []
    font_id = 3 + len(page_texts) * 2
    next_id = 3

    page_objects: list[bytes] = []
    for text in page_texts:
        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        page_ids.append(page_id)

        if text:
            escaped = _escape_pdf_text(text)
            stream_data = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        else:
            stream_data = b""

        page_objects.append(
            (
                f"{page_id} 0 obj\n"
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
                f"/Contents {content_id} 0 R >>\nendobj\n"
            ).encode("latin-1")
        )
        page_objects.append(
            (
                f"{content_id} 0 obj\n<< /Length {len(stream_data)} >>\nstream\n"
            ).encode("latin-1")
            + stream_data
            + b"\nendstream\nendobj\n"
        )

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>\nendobj\n".encode(
            "latin-1"
        )
    )
    objects.extend(page_objects)
    objects.append(
        f"{font_id} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".encode(
            "latin-1"
        )
    )

    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(output))
        output.extend(obj)

    xref_offset = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))

    output.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(output)


def test_load_pdf_from_bytes_preserves_page_numbers() -> None:
    pdf_bytes = _make_pdf_bytes(["Hello from page one.", "Second page facts."])
    pages = load_pdf(io.BytesIO(pdf_bytes))

    assert pages == [
        PDFPage(page_number=1, text="Hello from page one."),
        PDFPage(page_number=2, text="Second page facts."),
    ]


def test_load_pdf_skips_blank_pages_and_keeps_original_numbers() -> None:
    pdf_bytes = _make_pdf_bytes(["Intro text.", "", "Third page content."])
    pages = load_pdf(io.BytesIO(pdf_bytes))

    assert len(pages) == 2
    assert pages[0] == PDFPage(page_number=1, text="Intro text.")
    assert pages[1] == PDFPage(page_number=3, text="Third page content.")


def test_load_pdf_from_file_path(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(_make_pdf_bytes(["Loaded from disk."]))

    pages = load_pdf(pdf_path)

    assert pages == [PDFPage(page_number=1, text="Loaded from disk.")]


def test_load_pdf_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError, match="PDF file not found"):
        load_pdf("/nonexistent/path/missing.pdf")


def test_load_pdf_all_blank_pages_raises_value_error() -> None:
    pdf_bytes = _make_pdf_bytes(["", ""])
    with pytest.raises(ValueError, match="No extractable text found"):
        load_pdf(io.BytesIO(pdf_bytes))


def test_load_pdf_invalid_bytes_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Could not read PDF file"):
        load_pdf(io.BytesIO(b"not a real pdf file"))
