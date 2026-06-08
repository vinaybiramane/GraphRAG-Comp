import pytest
from unittest.mock import MagicMock, patch

from graphrag_compare.adapters.embeddings.sentence_transformers import SentenceTransformerEmbedder
from graphrag_compare.core.ports.embeddings import EmbeddingProvider


def test_satisfies_port():
    with patch("graphrag_compare.adapters.embeddings.sentence_transformers.SentenceTransformer") as MockST:
        mock_model = MagicMock()
        MockST.return_value = mock_model
        mock_model.get_sentence_embedding_dimension.return_value = 1024
        import numpy as np
        mock_model.encode.return_value = np.array([[0.1] * 1024, [0.2] * 1024])
        emb: EmbeddingProvider = SentenceTransformerEmbedder(model_name="BAAI/bge-m3")
        assert emb.dimension == 1024
        vectors = emb.embed(["hello", "world"])
        assert len(vectors) == 2
        assert len(vectors[0]) == 1024


def test_embed_returns_list_of_lists():
    with patch("graphrag_compare.adapters.embeddings.sentence_transformers.SentenceTransformer") as MockST:
        mock_model = MagicMock()
        MockST.return_value = mock_model
        mock_model.get_sentence_embedding_dimension.return_value = 8
        import numpy as np
        mock_model.encode.return_value = np.array([[0.1] * 8])
        emb = SentenceTransformerEmbedder(model_name="mock")
        result = emb.embed(["test"])
        assert isinstance(result, list)
        assert isinstance(result[0], list)
        assert isinstance(result[0][0], float)
