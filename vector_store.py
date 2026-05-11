"""
Module 3: In-Memory Vector Indexing
- No external DB (Pinecone/Weaviate etc.)
- Pure numpy cosine similarity
- Store chunks + embeddings in memory (list/dict)
"""

import numpy as np


class InMemoryVectorStore:
    """Simple in-memory vector store using cosine similarity."""

    def __init__(self):
        self.chunks: list[str] = []
        self.embeddings: list[np.ndarray] = []

    def add(self, chunks: list[str], embeddings: list[np.ndarray]):
        """Index chunks and their embeddings."""
        self.chunks.extend(chunks)
        self.embeddings.extend(embeddings)
        print(f"[VectorStore] Indexed {len(chunks)} chunks. Total: {len(self.chunks)}")

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot = np.dot(vec1, vec2)
        norm = np.linalg.norm(vec1) * np.linalg.norm(vec2)
        return dot / norm if norm != 0 else 0.0

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[str]:
        """
        Find top_k most similar chunks to query embedding.
        Returns list of matched text chunks.
        """
        if not self.embeddings:
            return []

        scores = [
            self._cosine_similarity(query_embedding, emb)
            for emb in self.embeddings
        ]

        # Get indices of top_k scores (descending)
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = [self.chunks[i] for i in top_indices]

        print(f"[VectorStore] Top {top_k} results retrieved.")
        return results
