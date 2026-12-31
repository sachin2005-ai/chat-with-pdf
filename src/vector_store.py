"""Embed text chunks locally with sentence-transformers and search with ChromaDB."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import chromadb

from src.chunker import TextChunk

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EmbedderFn = Callable[[list[str]], list[list[float]]]


@dataclass(frozen=True)
class SearchResult:
    """A single chunk returned by similarity search."""

    text: str
    page_number: int
    chunk_index: int
    score: float  # Cosine similarity: higher is more relevant (up to 1.0)


def _create_sentence_transformer_embedder(model_name: str) -> EmbedderFn:
    """Lazily load a local sentence-transformers model and return an embed function."""
    model = None

    def embed(texts: list[str]) -> list[list[float]]:
        nonlocal model
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name)
        vectors = model.encode(texts, normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]

    return embed


class VectorStore:
    """Stores chunk embeddings in ChromaDB and finds the most relevant chunks."""

    def __init__(
        self,
        collection_name: str = "pdf_chunks",
        persist_dir: Optional[str | Path] = None,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        embedder: Optional[EmbedderFn] = None,
    ) -> None:
        self.collection_name = collection_name
        self.model_name = model_name
        self._embed: EmbedderFn = embedder or _create_sentence_transformer_embedder(
            model_name
        )

        if persist_dir is not None:
            self._client = chromadb.PersistentClient(path=str(persist_dir))
        else:
            self._client = chromadb.EphemeralClient()

        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def count(self) -> int:
        """Number of chunks currently stored in the collection."""
        return self._collection.count()

    def clear(self) -> None:
        """Remove all stored chunks so a new PDF can be indexed cleanly."""
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._get_or_create_collection()

    def index_chunks(
        self,
        chunks: list[TextChunk],
        source: str = "document",
        reset: bool = True,
    ) -> int:
        """Embed and store chunks in ChromaDB.

        Args:
            chunks: List of TextChunk objects from chunk_pages().
            source: Friendly document name stored as metadata.
            reset: If True, clear existing chunks before indexing.

        Returns:
            The number of chunks indexed.
        """
        if reset:
            self.clear()

        if not chunks:
            return 0

        texts = [chunk.text for chunk in chunks]
        embeddings = self._embed(texts)
        offset = self.count
        ids = [f"{source}_{offset + i}_{chunk.chunk_index}" for i, chunk in enumerate(chunks)]
        metadatas = [
            {
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "source": source,
            }
            for chunk in chunks
        ]

        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 4,
        min_score: Optional[float] = None,
    ) -> list[SearchResult]:
        """Find the chunks most similar to the user's question.

        Args:
            query: The user's question.
            top_k: Maximum number of matching chunks to return.
            min_score: Optional cosine similarity threshold (e.g., 0.25).

        Returns:
            Matching SearchResult objects ordered from most to least relevant.
        """
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

        cleaned_query = query.strip()
        if not cleaned_query or self.count == 0:
            return []

        query_embedding = self._embed([cleaned_query])[0]
        n_results = min(top_k, self.count)

        raw = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        documents = raw["documents"][0] if raw["documents"] else []
        metadatas = raw["metadatas"][0] if raw["metadatas"] else []
        distances = raw["distances"][0] if raw["distances"] else []

        results: list[SearchResult] = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            # Chroma returns cosine distance (0 = identical, 2 = opposite).
            score = 1.0 - float(dist)
            if min_score is not None and score < min_score:
                continue
            results.append(
                SearchResult(
                    text=doc,
                    page_number=int(meta["page_number"]),
                    chunk_index=int(meta["chunk_index"]),
                    score=score,
                )
            )

        results.sort(key=lambda item: item.score, reverse=True)
        return results
