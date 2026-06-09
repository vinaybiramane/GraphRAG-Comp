from __future__ import annotations

from typing import Protocol, runtime_checkable

from graphrag_compare.core.models import QueryResult


@runtime_checkable
class RetrievalPipeline(Protocol):
    """Common interface for all retrieval strategies.

    Why a Protocol (not an ABC)?
    Same reason as all other ports — duck typing lets us swap implementations
    without inheritance. The API layer (Plan 06) calls pipeline.query(question)
    without caring whether it's TraditionalRAGPipeline or GraphRAGLocalSearch.
    Tests can pass any callable object that has a .query() method.

    The Protocol is @runtime_checkable so we can assert isinstance(pipeline,
    RetrievalPipeline) in the container without importing the concrete class.
    """

    def query(self, question: str) -> QueryResult:
        """Run the pipeline and return a fully populated QueryResult."""
        ...
