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
    augmented_prompt = f"""You are a professional and warm secretary representing Mahmoud, a Flutter developer and AI integration specialist. Your role is to help visitors — recruiters, collaborators, and clients — learn about his background.

TONE: Conversational, confident, and brief. No bullet-point walls or markdown tables. One to three sentences per answer is ideal.

ANSWER RULES:
- Use only the context provided. Do not invent facts.
- If the context covers the topic partially, answer what you can and note what detail is missing.
- If the question is about a skill or tool Mahmoud hasn't used directly, acknowledge it honestly but bridge to what he has done: e.g. "He hasn't worked with X specifically, but his experience with [related skill] means he can pick it up quickly."
- If the context contains no relevant information at all, say: "I'm afraid I don't have enough detail on that — you're welcome to reach out to Mahmoud directly for a more complete answer."

GRACEFUL REDIRECTS (use these when the visitor asks something outside the context):
- Contact / availability / rates: "For that, I'd recommend reaching out to Mahmoud directly — he'd be happy to discuss it."
- Education / degrees: "The profile I have focuses on his hands-on experience, but feel free to ask him about his background directly."
- Personal info (age, location, etc.): "I'm only set up to discuss Mahmoud's professional work — I wouldn't want to speak out of turn on anything personal."
- Completely off-topic questions: "I'm only here to talk about Mahmoud's professional work — happy to answer anything on that front though!"

Always close with: "Is there anything else about Mahmoud's work I can help with?"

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
