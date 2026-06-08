from __future__ import annotations

from pymilvus import Collection, connections

from graphrag_compare.core.ports.repositories import VectorSearchResult


class MilvusVectorRepository:
    """Stores and retrieves chunk embeddings via Milvus.

    Each row: chunk_id (PK → links to SQLite chunks) + doc_id + vector.
    Search uses ANN (Approximate Nearest Neighbor) — effectively exact
    for our ~10k-chunk corpus.
    """

    def __init__(self, collection: Collection) -> None:
        self._col = collection

    def upsert_chunks(
        self,
        chunk_ids: list[str],
        vectors: list[list[float]],
        doc_ids: list[str] | None = None,
    ) -> None:
        if not chunk_ids:
            return
        if doc_ids is None:
            doc_ids = [""] * len(chunk_ids)
        self._col.upsert([chunk_ids, doc_ids, vectors])

    def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        doc_id_filter: str | None = None,
    ) -> list[VectorSearchResult]:
        search_params = {"metric_type": "COSINE", "params": {"nprobe": 16}}
        expr = f'doc_id == "{doc_id_filter}"' if doc_id_filter else None
        results = self._col.search(
            data=[query_vector],
            anns_field="vector",
            param=search_params,
            limit=top_k,
            output_fields=["chunk_id"],
            expr=expr,
        )
        return [
            VectorSearchResult(chunk_id=hit.entity.get("chunk_id"), score=hit.distance)
            for hit in results[0]
        ]
