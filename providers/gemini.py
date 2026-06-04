# import os

# from google import genai

# from .base import EmbeddingProvider, LLMProvider

# _client: genai.Client | None = None


# def _get_client() -> genai.Client:
#     global _client
#     if _client is None:
#         _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
#     return _client


# class GeminiLLMProvider(LLMProvider):
#     def __init__(self, model: str = "gemini-2.0-flash-lite") -> None:
#         self._model = model

#     def generate(self, prompt: str) -> str:
#         response = _get_client().models.generate_content(
#             model=self._model,
#             contents=prompt,
#         )
#         return response.text


# class GeminiEmbeddingProvider(EmbeddingProvider):
#     def __init__(self, model: str = "models/gemini-embedding-2") -> None:
#         self._model = model

#     def embed(self, texts: list[str]) -> list[list[float]]:
#         return [
#             _get_client()
#             .models.embed_content(
#                 model=self._model,
#                 contents=text,
#             )
#             .embeddings[0]
#             .values
#             for text in texts
#         ]
