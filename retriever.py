"""
Module 4: Retriever
- Takes user query
- Embeds query using FastEmbed
- Searches vector store
- Returns relevant context
"""

from embedding import create_query_embedding
from vector_store import InMemoryVectorStore


def retrieve(query: str, store: InMemoryVectorStore, top_k: int = 3) -> str:
    """
    Full retrieval flow:
    1. Embed the query
    2. Search vector store
    3. Return joined context string
    """
    print(f"[Retriever] Query: '{query}'")

    query_embedding = create_query_embedding(query)
    results = store.search(query_embedding, top_k=top_k)

    context = "\n\n".join(results)
    return context
