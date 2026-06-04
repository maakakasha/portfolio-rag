import ollama

from .base import EmbeddingProvider, LLMProvider


class OllamaLLMProvider(LLMProvider):
    def __init__(self, model: str = "qwen2.5:0.5b") -> None:
        self._model = model

    def generate(self, prompt: str) -> str:
        response = ollama.chat(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
        )
        return response["message"]["content"]


class OllamaEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model: str = "nomic-embed-text") -> None:
        self._model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [
            ollama.embeddings(model=self._model, prompt=text)["embedding"]
            for text in texts
        ]
