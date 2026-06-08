from __future__ import annotations

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

COLLECTION_NAME = "graphrag_chunks"


def get_or_create_collection(host: str, port: int, dim: int) -> Collection:
    """Connect to Milvus and return the chunks collection, creating it if needed.

    Schema:
    - chunk_id: primary key (string, links back to SQLite chunks table)
    - vector: the embedding (FLOAT_VECTOR of `dim` dimensions)
    - doc_id: for filtering by document

    Index: IVF_FLAT with cosine metric — good balance of speed and accuracy
    for a ~10k-vector corpus (200 movies × ~50 chunks each).
    """
    connections.connect(host=host, port=str(port))

    if utility.has_collection(COLLECTION_NAME):
        return Collection(COLLECTION_NAME)

    fields = [
        FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=256, is_primary=True),
        FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
    ]
    schema = CollectionSchema(fields=fields, description="Movie corpus chunk embeddings")
    collection = Collection(name=COLLECTION_NAME, schema=schema)
    return collection


def build_index(collection: Collection) -> None:
    """Build ANN index. Call once after all chunks are ingested."""
    index_params = {
        "metric_type": "COSINE",
        "index_type": "IVF_FLAT",
        "params": {"nlist": 128},
    }
    collection.create_index(field_name="vector", index_params=index_params)
    collection.load()
