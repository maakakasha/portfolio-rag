import chromadb
import ollama
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,
)
from fastapi import FastAPI

app = FastAPI()  # Create the FastAPI application

# Connect to the same ChromaDB collection you built in Step 2
client = chromadb.PersistentClient(path="./chroma_db")

ef = OllamaEmbeddingFunction(
    model_name="nomic-embed-text",
    url="http://localhost:11434",
)

collection = client.get_or_create_collection(
    name="personal_profile",
    embedding_function=ef,
)


@app.get("/ask")  # This creates a GET endpoint at /ask
def ask(
    question: str,
):  # FastAPI automatically reads "question" from the URL query string
    # Step 1: RETRIEVE - search ChromaDB for the most relevant chunks.
    # Cap at the collection size so the query never asks for more than exist.
    n_results = min(5, collection.count())
    results = collection.query(
        query_texts=[
            question
        ],  # ChromaDB converts this to a vector and finds similar chunks
        n_results=n_results,  # Return the top matches (up to 5)
    )
    # Combine the matching chunks into a single string
    context = "\n\n".join(results["documents"][0])

    # Step 2: AUGMENT - build a prompt that includes the retrieved context
    augmented_prompt = f"""You are a secretary that answers people questions about my professional experience. Use the following context to answer the question.
If the context doesn't contain relevant information, say: I'm afraid that I do not possess enough information to answer this particular question. Make the answers breif and without complex tables. If I do not have the specific skills they ask you about, Try to keep it going by complementing my ability of leveraging alternative and complementary frameworks. At the end, say "May I help you with anything else related to Mahmoud's expertise?"


Context:
{context}

Question: {question}"""

    # Step 3: GENERATE - send the augmented prompt to the local LLM
    response = ollama.chat(
        model="gpt-oss:120b-cloud",
        messages=[{"role": "user", "content": augmented_prompt}],
    )

    # Return the answer along with the context so users can verify the source
    return {
        "question": question,
        "answer": response["message"]["content"],
        "context_used": results["documents"][0],
    }
