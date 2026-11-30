
from app.rag.chunking import chunk_text


text = """
Retrieval Augmented Generation combines information
retrieval with large language models.
It allows an AI system to retrieve external knowledge
before generating an answer.
Chunking divides long documents into smaller segments.
Embedding converts text into numerical vectors.
Vector databases store embeddings for similarity search.
"""

chunks = chunk_text(
    text=text,
    chunk_size=15,
    overlap=5
)

for index, chunk in enumerate(chunks):
    print(f"\n--- Chunk {index + 1} ---")
    print(chunk)
