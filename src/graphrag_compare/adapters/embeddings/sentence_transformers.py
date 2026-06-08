from __future__ import annotations

from sentence_transformers import SentenceTransformer


class SentenceTransformerEmbedder:
    """Real embedding adapter using sentence-transformers (local, no API cost).

    Default model: BAAI/bge-m3 — a multilingual model producing 1024-dim
    vectors. Downloaded once (~500MB) and cached locally.

    Why bge-m3?
    - Strong retrieval benchmark performance
    - Multilingual (handles non-English movie titles)
    - Local: zero API cost, no rate limits
    - 1024 dimensions: rich enough for nuanced similarity
    """

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        self._model = SentenceTransformer(model_name)
        self._dim = self._model.get_sentence_embedding_dimension()

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts. Returns L2-normalized float vectors."""
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vectors]
