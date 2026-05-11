"""
Module 1: Document Ingestion + Preprocessing
- Load text/pdf content
- Clean and preprocess text
- Split into chunks
"""

import re


def load_text_file(filepath: str) -> str:
    """Load raw text from a .txt file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def preprocess_text(text: str) -> str:
    """
    Clean raw text:
    - Remove extra whitespace
    - Remove special characters
    - Normalize newlines
    """
    # Remove special characters (keep letters, digits, punctuation)
    text = re.sub(r"[^\w\s.,!?;:\'\"-]", "", text)

    # Replace multiple spaces with single space
    text = re.sub(r" +", " ", text)

    # Normalize multiple newlines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 50) -> list[str]:
    """
    Split text into overlapping chunks.
    - chunk_size: number of words per chunk
    - overlap: number of overlapping words between chunks
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap  # Move forward with overlap

    return chunks


def ingest(filepath: str) -> list[str]:
    """Full ingestion pipeline: load -> preprocess -> chunk."""
    raw_text = load_text_file(filepath)
    clean_text = preprocess_text(raw_text)
    chunks = chunk_text(clean_text)
    print(f"[Ingestion] Loaded and split into {len(chunks)} chunks.")
    return chunks

