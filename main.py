"""
main.py - Entry Point
Ties all modules together:
ingestion -> embedding -> vector_store -> retriever
"""
from groq import Groq
from ingestion import ingest
from embedding import create_embeddings
from vector_store import InMemoryVectorStore
from retriever import retrieve
from dotenv import load_dotenv
import os
load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def build_pipeline(filepath: str) -> InMemoryVectorStore:
    """
    Step 1: Ingest document
    Step 2: Create embeddings
    Step 3: Index into vector store
    """
    # Step 1 - Ingest
    chunks = ingest(filepath)

    # Step 2 - Embed
    embeddings = create_embeddings(chunks)

    # Step 3 - Index
    store = InMemoryVectorStore()
    store.add(chunks, embeddings)

    return store


# def answer_query(query: str, store: InMemoryVectorStore) -> str:
#     """
#     Step 4: Retrieve relevant context for query.
#     (In real RAG, you'd pass this context to an LLM)
#     """
#     context = retrieve(query, store)

#     # Simulate LLM response (replace with actual LLM call if needed)
#     response = f"""
# --- Retrieved Context ---
# {context}

# --- Answer (based on context) ---
# [In real RAG, pass the above context to an LLM to generate the final answer]
# """
#     return response

def answer_query(query, store):
    context = retrieve(query, store)
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "Answer based on the context provided."},
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {query}"}
        ]
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    # --- Demo ---
    # Create a sample document for testing
    sample_text = """sample_document.txt"""

    # Build the pipeline
    store = build_pipeline("sample_document.txt")

    # Query
    query = "What is machine learning?"
    result = answer_query(query, store)
    print(result)
