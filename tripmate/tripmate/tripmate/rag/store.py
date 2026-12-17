"""In-memory vector store using cosine similarity."""

from collections.abc import Iterable
from typing import Protocol

import numpy as np

from tripmate.rag.loader import Chunk


class Embedder(Protocol):
    def passage_embed(self, texts: list[str]) -> Iterable[np.ndarray]: ...

    def query_embed(self, query: str) -> Iterable[np.ndarray]: ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


class VectorStore:
    def __init__(self, chunks: list[Chunk], embedder: Embedder) -> None:
        if not chunks:
            raise ValueError("VectorStore needs at least one chunk.")
        self._chunks = chunks
        self._embedder = embedder
        vectors = list(embedder.passage_embed([c.render() for c in chunks]))
        self._matrix = _normalise(np.array(vectors, dtype=float))

    @property
    def cities(self) -> list[str]:
        return sorted({c.city for c in self._chunks})

    def search(self, query: str, top_k: int = 3, cities: list[str] | None = None) -> list[Chunk]:
        """Return the closest chunks, optionally limited to certain cities."""
        query_vector = np.array(list(self._embedder.query_embed(query)), dtype=float)
        scores = self._matrix @ _normalise(query_vector)[0]
        ranked = (self._chunks[i] for i in np.argsort(-scores))
        if cities:
            ranked = (c for c in ranked if c.city in cities)
        return list(ranked)[:top_k]