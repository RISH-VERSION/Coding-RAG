"""
Module 2: Embedding Creation using FastEmbed
- Uses BAAI/bge-small-en model (lightweight, fast)
- Converts text chunks into vector embeddings
"""

from fastembed import TextEmbedding
import numpy as np

# Load model once (reuse across calls)
_model = None


def get_model() -> TextEmbedding:
    """Lazy load the FastEmbed model."""
    global _model
    if _model is None:
        print("[Embedding] Loading FastEmbed model...")
        _model = TextEmbedding("BAAI/bge-small-en-v1.5")
        print("[Embedding] Model loaded.")
    return _model


def create_embeddings(chunks: list[str]) -> list[np.ndarray]:
    """
    Convert list of text chunks into embeddings.
    Returns list of numpy arrays (one per chunk).
    """
    model = get_model()
    embeddings = list(model.embed(chunks))
    print(f"[Embedding] Created {len(embeddings)} embeddings.")
    return embeddings


def create_query_embedding(query: str) -> np.ndarray:
    """Convert a single query string into an embedding."""
    model = get_model()
    embedding = list(model.embed([query]))[0]
    return embedding
