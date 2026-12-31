"""Streamlit web UI for Chat with Your PDF."""

import hashlib
import io
import os
import uuid
from typing import Optional

import streamlit as st
from dotenv import load_dotenv

from src.chunker import chunk_pages
from src.llm import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MIN_SCORE,
    NOT_FOUND_MESSAGE,
    answer_question,
)
from src.pdf_loader import load_pdf
from src.vector_store import DEFAULT_EMBEDDING_MODEL, VectorStore


def _has_api_key() -> bool:
    """Check whether GEMINI_API_KEY is configured without exposing its value."""
    load_dotenv()
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def _file_fingerprint(uploaded_bytes: bytes, filename: str) -> str:
    """Create a short unique fingerprint so each uploaded PDF is indexed once."""
    digest = hashlib.sha256(uploaded_bytes).hexdigest()[:16]
    return f"{filename}:{len(uploaded_bytes)}:{digest}"


def _format_pages_label(page_numbers: list[int]) -> str:
    """Format page numbers nicely, e.g. 'Page 2' or 'Pages 2, 5'."""
    if not page_numbers:
        return ""
    if len(page_numbers) == 1:
        return f"Page {page_numbers[0]}"
    return "Pages " + ", ".join(str(p) for p in page_numbers)


@st.cache_resource(show_spinner="Loading local embedding model (first time only)...")
def load_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL):
    """Load the local sentence-transformers model once and reuse it."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def embed(texts: list[str]) -> list[list[float]]:
        vectors = model.encode(texts, normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]

    return embed


def _init_session_state() -> None:
    """Initialize Streamlit session state keys on first run."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "doc_id" not in st.session_state:
        st.session_state.doc_id = None
    if "doc_stats" not in st.session_state:
        st.session_state.doc_stats = None
    if "collection_name" not in st.session_state:
        st.session_state.collection_name = f"pdf_{uuid.uuid4().hex}"
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None


def _get_vector_store() -> VectorStore:
    """Return this browser session's VectorStore, creating it lazily."""
    if st.session_state.vector_store is None:
        embedder = load_embedder(DEFAULT_EMBEDDING_MODEL)
        st.session_state.vector_store = VectorStore(
            collection_name=st.session_state.collection_name,
            embedder=embedder,
        )
    return st.session_state.vector_store


def _friendly_llm_error(exc: Exception) -> str:
    """Turn common API or config errors into clear, safe user messages."""
    message = str(exc)
    lower = message.lower()

    if "gemini_api_key is missing" in lower:
        return (
            "Your `GEMINI_API_KEY` is missing. Add it to your local `.env` file "
            "and try again."
        )
    if "api_key_invalid" in lower or "api key not valid" in lower or "401" in lower:
        return (
            "The Gemini API key was rejected. Double-check `GEMINI_API_KEY` in "
            "your `.env` file."
        )
    if "429" in lower or "quota" in lower or "rate limit" in lower or "resource_exhausted" in lower:
        return "Gemini API rate limit or quota reached. Please wait a moment and try again."
    if "404" in lower or ("not found" in lower and "model" in lower):
        model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        return (
            f"The configured Gemini model (`{model}`) was not found. "
            "Check `GEMINI_MODEL` in your `.env` file."
        )
    return f"Could not generate an answer right now: {message}"


def _render_sources(page_numbers: list[int], sources: list[dict]) -> None:
    """Display cited page numbers and expandable matching excerpts."""
    if not page_numbers:
        return
    st.caption(f"Sources: {_format_pages_label(page_numbers)}")
    if sources:
        with st.expander("View retrieved excerpts"):
            for item in sources:
                st.markdown(
                    f"**Page {item['page_number']}** "
                    f"(relevance: `{item['score']:.2f}`)"
                )
                st.write(item["text"])
                st.divider()


def _index_uploaded_pdf(uploaded_bytes: bytes, filename: str) -> Optional[dict]:
    """Load, chunk, and index a newly uploaded PDF. Returns document stats or None."""
    try:
        with st.spinner("Reading PDF pages..."):
            pages = load_pdf(io.BytesIO(uploaded_bytes))
        with st.spinner("Splitting text into overlapping chunks..."):
            chunks = chunk_pages(pages)
            if not chunks:
                raise ValueError("No text chunks could be created from this PDF.")
        with st.spinner("Creating local embeddings and indexing in ChromaDB..."):
            store = _get_vector_store()
            indexed_count = store.index_chunks(chunks, source=filename, reset=True)
    except ValueError as exc:
        st.sidebar.error(str(exc))
        return None
    except Exception as exc:
        st.sidebar.error(f"Unexpected error while processing the PDF: {exc}")
        return None

    return {
        "filename": filename,
        "page_count": len(pages),
        "chunk_count": indexed_count,
    }


def main() -> None:
    st.set_page_config(
        page_title="Chat with Your PDF",
        page_icon="📄",
        layout="centered",
    )
    _init_session_state()

    st.title("Chat with Your PDF")
    st.caption(
        "Upload a PDF, ask questions, and get grounded answers with page numbers. "
        f'If the PDF does not contain the answer, I will say "{NOT_FOUND_MESSAGE}".'
    )

    api_key_ready = _has_api_key()
    if not api_key_ready:
        st.warning(
            "`GEMINI_API_KEY` is not set yet. Copy `.env.example` to `.env`, "
            "paste your Gemini API key, and save the file before asking questions."
        )

    with st.sidebar:
        st.header("1. Upload PDF")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=["pdf"],
            help="Text-based PDFs work best. Scanned image-only PDFs are not supported.",
        )

        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            fingerprint = _file_fingerprint(file_bytes, uploaded_file.name)

            if fingerprint != st.session_state.doc_id:
                stats = _index_uploaded_pdf(file_bytes, uploaded_file.name)
                if stats is not None:
                    st.session_state.doc_id = fingerprint
                    st.session_state.doc_stats = stats
                    st.session_state.messages = []
                else:
                    st.session_state.doc_id = None
                    st.session_state.doc_stats = None

        if st.session_state.doc_stats is not None:
            stats = st.session_state.doc_stats
            st.success(f"Ready: **{stats['filename']}**")
            st.write(
                f"- Pages with text: **{stats['page_count']}**\n"
                f"- Searchable chunks: **{stats['chunk_count']}**"
            )
        else:
            st.info("Upload a PDF to begin chatting.")

        st.divider()
        st.header("2. Search Settings")
        top_k = st.slider("Chunks to retrieve", min_value=1, max_value=8, value=4)
        min_score = st.slider(
            "Minimum relevance score",
            min_value=0.0,
            max_value=0.8,
            value=float(DEFAULT_MIN_SCORE),
            step=0.05,
            help="Higher values are stricter and reject weak matches sooner.",
        )

        if st.button("Clear chat history", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.caption(
            f"Embeddings: `{DEFAULT_EMBEDDING_MODEL}` (local)\n\n"
            f"LLM: `{os.getenv('GEMINI_MODEL', DEFAULT_GEMINI_MODEL)}`"
        )

    # Render conversation history.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_sources(
                    message.get("page_numbers", []),
                    message.get("sources", []),
                )

    # Chat input for new questions.
    prompt = st.chat_input("Ask a question about your PDF...")
    if prompt is not None:
        question = prompt.strip()
        if not question:
            st.warning("Please enter a non-empty question.")
            return

        if st.session_state.doc_stats is None or st.session_state.vector_store is None:
            st.error("Please upload and process a PDF first before asking a question.")
            return

        if not _has_api_key():
            st.error(
                "Missing `GEMINI_API_KEY`. Add your key to `.env` and ask again."
            )
            return

        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching the PDF and generating an answer..."):
                    results = st.session_state.vector_store.search(
                        question,
                        top_k=top_k,
                        min_score=min_score,
                    )
                    response = answer_question(
                        question,
                        results,
                        min_score=min_score,
                    )
            except Exception as exc:
                error_message = _friendly_llm_error(exc)
                st.error(error_message)
                return

            st.markdown(response.answer)
            serialized_sources = [
                {
                    "page_number": item.page_number,
                    "score": item.score,
                    "text": item.text,
                }
                for item in response.sources
            ]
            _render_sources(response.page_numbers, serialized_sources)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": response.answer,
                    "page_numbers": response.page_numbers,
                    "sources": serialized_sources,
                }
            )


if __name__ == "__main__":
    main()
