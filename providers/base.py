from abc import ABC, abstractmethod


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str: ...


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class ChromaEmbeddingAdapter:
    """Adapts EmbeddingProvider to ChromaDB's duck-typed embedding function interface."""

    def __init__(self, provider: EmbeddingProvider) -> None:
        self._provider = provider

    def name(self) -> str:
        return f"custom-{type(self._provider).__name__.lower()}"

    def __call__(self, input: list[str]) -> list[list[float]]:
        return self._provider.embed(input)

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self._provider.embed(input)
