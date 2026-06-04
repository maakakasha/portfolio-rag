import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,
)

from chunker import chunk_profile

# Load the profile document
with open("profile.txt", "r") as f:
    text = f.read()

# Chunk by section, grouping every two paragraphs of a section together
chunks = chunk_profile(text)

print(f"Loaded {len(chunks)} chunks from profile.txt")


# Initialize ChromaDB - PersistentClient saves data to disk so it survives restarts
client = chromadb.PersistentClient(path="./chroma_db")

# Connect to Ollama's embedding model to convert text into vectors
ef = OllamaEmbeddingFunction(
    model_name="nomic-embed-text",
    url="http://localhost:11434",  # Ollama's default local address
)

# Rebuild the collection from scratch so the new chunks fully replace the old ones
client.delete_collection(name="personal_profile") if any(
    c.name == "personal_profile" for c in client.list_collections()
) else None

collection = client.get_or_create_collection(
    name="personal_profile",
    embedding_function=ef,  # Tells ChromaDB how to convert text to vectors
)


# Add chunks to the collection - ChromaDB automatically generates embeddings
collection.add(
    ids=[f"chunk{i}" for i in range(len(chunks))],  # Unique ID for each chunk
    documents=[c.text for c in chunks],  # The actual text content
    metadatas=[
        {"source": "profile", "chunk_index": i, **c.metadata}
        for i, c in enumerate(chunks)
    ],
)

print(f"Added {len(chunks)} chunks to the 'personal_profile' collection.")
print("Knowledge base built successfully!")
