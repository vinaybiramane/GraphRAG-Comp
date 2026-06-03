from __future__ import annotations

import hashlib
import math


class FakeEmbedder:
    """Deterministic, offline embeddings for tests and POC default.

    Produces L2-normalized vectors derived from a hash of the input text, so the
    same text always maps to the same vector and different texts differ.
    """

    def __init__(self, dimension: int = 1024) -> None:
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def _one(self, text: str) -> list[float]:
        values: list[float] = []
        counter = 0
        while len(values) < self._dim:
            digest = hashlib.sha256(f"{text}:{counter}".encode()).digest()
            for byte in digest:
                values.append((byte / 255.0) * 2.0 - 1.0)  # in [-1, 1]
                if len(values) == self._dim:
                    break
            counter += 1
        norm = math.sqrt(sum(v * v for v in values)) or 1.0
        return [v / norm for v in values]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]
