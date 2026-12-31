"""Tests for src.vector_store using real ChromaDB with a deterministic fake embedder."""

import uuid

import pytest

from src.chunker import TextChunk
from src.vector_store import SearchResult, VectorStore


def _keyword_embedder(texts: list[str]) -> list[list[float]]:
    """Tiny deterministic 3D bag-of-topics embedder for fast, offline unit tests.

    Dimensions: [python/code, cats/pets, budget/finance]
    """
    vectors: list[list[float]] = []
    for text in texts:
        lower = text.lower()
        python_score = sum(lower.count(w) for w in ("python", "code", "pytest", "function"))
        pets_score = sum(lower.count(w) for w in ("cat", "kitten", "pet", "meow"))
        finance_score = sum(lower.count(w) for w in ("budget", "revenue", "cost", "profit"))
        vec = [float(python_score), float(pets_score), float(finance_score)]
        # Avoid zero vectors so cosine distance stays well-defined.
        if vec == [0.0, 0.0, 0.0]:
            vec = [0.001, 0.001, 0.001]
        vectors.append(vec)
    return vectors


def _make_store(persist_dir=None) -> VectorStore:
    return VectorStore(
        collection_name=f"test_{uuid.uuid4().hex}",
        persist_dir=persist_dir,
        embedder=_keyword_embedder,
    )


def test_index_and_search_returns_most_relevant_page() -> None:
    store = _make_store()
    chunks = [
        TextChunk(text="Cats and kittens love naps.", page_number=1, chunk_index=0),
        TextChunk(text="Python code uses pytest for testing.", page_number=3, chunk_index=1),
        TextChunk(text="Annual revenue and budget rose.", page_number=5, chunk_index=2),
    ]

    indexed = store.index_chunks(chunks, source="guide.pdf")
    assert indexed == 3
    assert store.count == 3

    results = store.search("How do I test Python code?", top_k=2)

    assert len(results) == 2
    assert isinstance(results[0], SearchResult)
    assert results[0].page_number == 3
    assert results[0].chunk_index == 1
    assert "Python" in results[0].text
    assert results[0].score > results[1].score


def test_search_clamps_top_k_when_store_has_fewer_chunks() -> None:
    store = _make_store()
    store.index_chunks(
        [TextChunk(text="Python function example.", page_number=2, chunk_index=0)]
    )

    results = store.search("python", top_k=10)
    assert len(results) == 1
    assert results[0].page_number == 2


def test_reset_replaces_previous_pdf_chunks() -> None:
    store = _make_store()
    store.index_chunks([TextChunk(text="Old cat document.", page_number=1, chunk_index=0)])
    assert store.count == 1

    store.index_chunks(
        [TextChunk(text="New budget report.", page_number=2, chunk_index=0)],
        source="new.pdf",
        reset=True,
    )
    assert store.count == 1
    results = store.search("budget", top_k=3)
    assert len(results) == 1
    assert results[0].text == "New budget report."
    assert results[0].page_number == 2


def test_min_score_filters_out_unrelated_chunks() -> None:
    store = _make_store()
    store.index_chunks(
        [TextChunk(text="Cats and kittens purr.", page_number=1, chunk_index=0)]
    )

    results = store.search("quarterly budget revenue", top_k=3, min_score=0.5)
    assert results == []


def test_empty_store_and_blank_query_return_empty_list() -> None:
    store = _make_store()
    assert store.search("anything") == []

    store.index_chunks([TextChunk(text="Some text", page_number=1, chunk_index=0)])
    assert store.search("   ") == []
    assert store.index_chunks([]) == 0
    assert store.count == 0


def test_invalid_top_k_raises() -> None:
    store = _make_store()
    with pytest.raises(ValueError, match="top_k must be greater than 0"):
        store.search("hello", top_k=0)


def test_persistent_store_survives_reopen(tmp_path) -> None:
    db_dir = tmp_path / "chroma_db"
    collection_name = f"persist_{uuid.uuid4().hex}"

    store1 = VectorStore(
        collection_name=collection_name,
        persist_dir=db_dir,
        embedder=_keyword_embedder,
    )
    store1.index_chunks(
        [TextChunk(text="Profit and budget forecast.", page_number=7, chunk_index=0)]
    )

    store2 = VectorStore(
        collection_name=collection_name,
        persist_dir=db_dir,
        embedder=_keyword_embedder,
    )
    assert store2.count == 1
    results = store2.search("budget", top_k=1)
    assert results[0].page_number == 7
