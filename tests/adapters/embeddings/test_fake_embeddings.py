import math

from graphrag_compare.core.ports.embeddings import EmbeddingProvider
from graphrag_compare.adapters.embeddings.fake import FakeEmbedder


def test_fake_embedder_satisfies_port_and_dim():
    emb: EmbeddingProvider = FakeEmbedder(dimension=8)
    vectors = emb.embed(["hello", "world"])
    assert emb.dimension == 8
    assert len(vectors) == 2
    assert all(len(v) == 8 for v in vectors)


def test_fake_embedder_is_deterministic_and_normalized():
    emb = FakeEmbedder(dimension=16)
    v1 = emb.embed(["inception"])[0]
    v2 = emb.embed(["inception"])[0]
    assert v1 == v2
    norm = math.sqrt(sum(x * x for x in v1))
    assert abs(norm - 1.0) < 1e-6


def test_different_text_gives_different_vector():
    emb = FakeEmbedder(dimension=16)
    assert emb.embed(["nolan"])[0] != emb.embed(["tarantino"])[0]
