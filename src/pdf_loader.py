"""Load a PDF file and extract text page by page while keeping page numbers."""

from dataclasses import dataclass
from pathlib import Path
from typing import IO, Union

from pypdf import PdfReader
from pypdf.errors import PdfReadError

PDFSource = Union[str, Path, IO[bytes]]


@dataclass(frozen=True)
class PDFPage:
    """Represents the extracted text from a single PDF page."""

    page_number: int  # 1-indexed page number shown in PDF viewers
    text: str


def _clean_text(raw_text: str) -> str:
    """Normalize line whitespace while preserving paragraph breaks."""
    lines = [line.strip() for line in raw_text.splitlines()]
    cleaned_lines: list[str] = []
    previous_blank = False

    for line in lines:
        if not line:
            if not previous_blank and cleaned_lines:
                cleaned_lines.append("")
            previous_blank = True
        else:
            cleaned_lines.append(line)
            previous_blank = False

    return "\n".join(cleaned_lines).strip()


def load_pdf(source: PDFSource) -> list[PDFPage]:
    """Read a PDF from a path or byte stream and return non-empty pages.

    Args:
        source: File path (str or Path) or binary file-like object.

    Returns:
        A list of PDFPage objects with 1-indexed page numbers.

    Raises:
        FileNotFoundError: If a path is given and the file does not exist.
        ValueError: If the file is invalid, encrypted, or has no extractable text.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")
        reader_input: PDFSource = path
    else:
        if hasattr(source, "seek"):
            source.seek(0)
        reader_input = source

    try:
        reader = PdfReader(reader_input)
    except (PdfReadError, OSError, ValueError) as exc:
        raise ValueError(f"Could not read PDF file: {exc}") from exc

    if reader.is_encrypted:
        raise ValueError("This PDF is password-protected and cannot be read.")

    pages: list[PDFPage] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            raise ValueError(
                f"Failed to extract text from page {page_number}: {exc}"
            ) from exc

        cleaned = _clean_text(raw_text)
        if cleaned:
            pages.append(PDFPage(page_number=page_number, text=cleaned))

    if not pages:
        raise ValueError(
            "No extractable text found in the PDF. "
            "It may be empty or contain only scanned images."
        )

    return pages
