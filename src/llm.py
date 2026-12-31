"""Generate grounded answers with page citations using the Gemini API."""

import os
import re
from dataclasses import dataclass
from typing import Any, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.vector_store import SearchResult

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
NOT_FOUND_MESSAGE = "not found in the document"
DEFAULT_MIN_SCORE = 0.20

SYSTEM_INSTRUCTION = f"""You are a careful PDF question-answering assistant.
Follow these rules strictly:
1. Answer ONLY using facts explicitly stated in the provided PDF excerpts.
2. Do NOT use outside knowledge, assumptions, or guesswork.
3. Cite page numbers inline in parentheses, like (Page 3) or (Pages 2, 5).
4. If the provided excerpts do not contain enough information to answer the question, reply with the exact phrase: {NOT_FOUND_MESSAGE}"""

_PAGE_CITATION_RE = re.compile(r"\bpages?\s+(\d+(?:\s*(?:,|and|&|-)\s*\d+)*)", re.IGNORECASE)


@dataclass(frozen=True)
class AnswerResponse:
    """Structured answer returned by Gemini along with page citations."""

    answer: str
    page_numbers: list[int]
    sources: list[SearchResult]


def _get_api_key(api_key: Optional[str] = None) -> str:
    """Read GEMINI_API_KEY from argument or environment/.env without logging it."""
    if api_key is None:
        load_dotenv()
        resolved = os.getenv("GEMINI_API_KEY", "").strip()
    else:
        resolved = api_key.strip()

    if not resolved:
        raise ValueError(
            "GEMINI_API_KEY is missing. Please add it to your .env file."
        )
    return resolved


def _get_model_name(model_name: Optional[str] = None) -> str:
    """Return the configured Gemini model name."""
    if model_name and model_name.strip():
        return model_name.strip()
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    return env_model or DEFAULT_GEMINI_MODEL


def _format_context(results: list[SearchResult]) -> str:
    """Format retrieved chunks with clear [Page N] headers for the prompt."""
    sections = [
        f"[Page {item.page_number}]\n{item.text}"
        for item in results
    ]
    return "\n\n".join(sections)


def _is_not_found(text: str) -> bool:
    """Return True when the model reports the answer is absent."""
    normalized = text.strip().lower().strip(".!\"'")
    return normalized == NOT_FOUND_MESSAGE


def _extract_cited_pages(answer: str, allowed_pages: set[int]) -> list[int]:
    """Extract valid page numbers cited in the answer text."""
    cited: set[int] = set()
    for match in _PAGE_CITATION_RE.finditer(answer):
        group = match.group(1)
        # Expand simple ranges like "2-4" and lists like "2, 5".
        for part in re.split(r"\s*(?:,|and|&)\s*", group):
            range_match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", part.strip())
            if range_match:
                start, end = int(range_match.group(1)), int(range_match.group(2))
                for num in range(min(start, end), max(start, end) + 1):
                    if num in allowed_pages:
                        cited.add(num)
            elif part.strip().isdigit():
                num = int(part.strip())
                if num in allowed_pages:
                    cited.add(num)
    return sorted(cited)


def build_prompt(question: str, results: list[SearchResult]) -> str:
    """Create the user prompt combining retrieved PDF excerpts and the question."""
    context = _format_context(results)
    return (
        f"PDF Excerpts:\n{context}\n\n"
        f"Question: {question.strip()}\n\n"
        f"Answer using only the excerpts above. Cite page numbers. "
        f"If the answer is not in the excerpts, say: {NOT_FOUND_MESSAGE}"
    )


def answer_question(
    question: str,
    results: list[SearchResult],
    *,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    min_score: float = DEFAULT_MIN_SCORE,
    client: Optional[Any] = None,
) -> AnswerResponse:
    """Answer a question strictly from retrieved PDF chunks using Gemini.

    Args:
        question: The user's question.
        results: Retrieved SearchResult chunks from VectorStore.search().
        api_key: Optional explicit API key (defaults to GEMINI_API_KEY in .env).
        model_name: Optional Gemini model name (defaults to GEMINI_MODEL or gemini-3.5-flash-lite).
        min_score: Minimum similarity score required before calling the LLM.
        client: Optional pre-built genai.Client (used for reuse or testing).

    Returns:
        AnswerResponse containing the answer text, cited page numbers, and source chunks.
    """
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    relevant_results = [r for r in results if r.score >= min_score]
    if not relevant_results:
        return AnswerResponse(
            answer=NOT_FOUND_MESSAGE,
            page_numbers=[],
            sources=[],
        )

    if client is None:
        key = _get_api_key(api_key)
        client = genai.Client(api_key=key)

    resolved_model = _get_model_name(model_name)
    prompt = build_prompt(cleaned_question, relevant_results)

    response = client.models.generate_content(
        model=resolved_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
        ),
    )

    answer_text = (getattr(response, "text", None) or "").strip()
    if not answer_text or _is_not_found(answer_text):
        return AnswerResponse(
            answer=NOT_FOUND_MESSAGE,
            page_numbers=[],
            sources=[],
        )

    allowed_pages = {item.page_number for item in relevant_results}
    cited_pages = _extract_cited_pages(answer_text, allowed_pages)
    if not cited_pages:
        cited_pages = sorted(allowed_pages)

    cited_sources = [item for item in relevant_results if item.page_number in cited_pages]

    return AnswerResponse(
        answer=answer_text,
        page_numbers=cited_pages,
        sources=cited_sources,
    )
