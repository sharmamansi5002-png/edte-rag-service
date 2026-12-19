"""Generate text embeddings for semantic retrieval."""

from typing import Any, cast


class EmbeddingService:
    """Generate vector embeddings using Sentence Transformers."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        """Load the sentence-transformer embedding model."""

        from sentence_transformers import SentenceTransformer

        self._model: Any = SentenceTransformer(model_name)

    def embed_text(self, text: str) -> list[float]:
        """Generate a normalized embedding for one text."""

        vector = self._model.encode(
            text,
            normalize_embeddings=True,
        )

        return cast(list[float], vector.tolist())

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized embeddings for multiple texts."""

        if not texts:
            return []

        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
        )

        return cast(list[list[float]], vectors.tolist())