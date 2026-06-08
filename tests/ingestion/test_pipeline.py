from unittest.mock import MagicMock

from graphrag_compare.ingestion.pipeline import IngestionPipeline, PipelineConfig
from graphrag_compare.core.models import Document
from graphrag_compare.adapters.llm.fake import FakeLLM
from graphrag_compare.adapters.embeddings.fake import FakeEmbedder


def _make_pipeline(state_repo=None):
    doc_repo = MagicMock()
    chunk_repo = MagicMock()
    state_repo = state_repo or MagicMock()
    state_repo.is_done.return_value = False
    chunk_repo.get_by_doc.return_value = []
    vector_repo = MagicMock()
    graph_repo = MagicMock()
    llm = FakeLLM(responses=['{"entities": [], "relationships": []}'])
    embedder = FakeEmbedder(dimension=8)
    config = PipelineConfig(chunk_max_chars=500, embedding_batch_size=4)
    return IngestionPipeline(
        doc_repo=doc_repo,
        chunk_repo=chunk_repo,
        state_repo=state_repo,
        vector_repo=vector_repo,
        graph_repo=graph_repo,
        llm=llm,
        embedder=embedder,
        config=config,
    )


def test_pipeline_stores_document():
    pipeline = _make_pipeline()
    doc = Document(
        doc_id="movie:1",
        title="Test",
        source="wikipedia",
        source_ref="x",
        raw_text="A film by a director.",
    )
    pipeline.ingest_document(doc)
    pipeline._doc_repo.upsert.assert_called_once_with(doc)


def test_pipeline_skips_completed_stages():
    state_repo = MagicMock()
    state_repo.is_done.return_value = True
    pipeline = _make_pipeline(state_repo=state_repo)
    doc = Document(
        doc_id="movie:1", title="T", source="w", source_ref="x",
        raw_text="Text."
    )
    pipeline.ingest_document(doc)
    # When all stages are already done, extract should not be called
    pipeline._graph_repo.upsert_entity.assert_not_called()
    pipeline._graph_repo.upsert_relationship.assert_not_called()


def test_pipeline_marks_stages_done():
    pipeline = _make_pipeline()
    doc = Document(
        doc_id="movie:1", title="T", source="w", source_ref="x",
        raw_text="A film directed by someone."
    )
    pipeline.ingest_document(doc)
    set_state_calls = pipeline._state_repo.set_state.call_args_list
    stages_marked = [c.args[1] for c in set_state_calls if c.args[2] == "done"]
    assert "chunk" in stages_marked
    assert "embed" in stages_marked
    assert "extract" in stages_marked
