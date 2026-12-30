"""Qdrant 端到端演示（CI 中部署 Qdrant 后运行）。"""

from __future__ import annotations

import os

from qdrant_client import models

from .qdrant_store import DEFAULT_QDRANT_URL, QdrantDocumentStore
from .store import DEFAULT_DIM

COLLECTION = "kb_docs_qdrant_demo"


def _unit(index: int, dim: int = DEFAULT_DIM) -> list[float]:
    vec = [0.0] * dim
    vec[index % dim] = 1.0
    return vec


def _docs() -> list[dict]:
    return [
        {
            "doc_id": 1,
            "title": "PostgreSQL MVCC",
            "category": "rdbms",
            "published_year": 2024,
            "content": "Relational databases use WAL and MVCC for isolation.",
            "embedding": _unit(0),
        },
        {
            "doc_id": 2,
            "title": "Milvus HNSW Index",
            "category": "vector-db",
            "published_year": 2025,
            "content": "HNSW is a graph-based ANN index.",
            "embedding": _unit(1),
        },
        {
            "doc_id": 3,
            "title": "Redis In-Memory Store",
            "category": "kv",
            "published_year": 2023,
            "content": "Redis keeps data in memory.",
            "embedding": _unit(2),
        },
        {
            "doc_id": 4,
            "title": "Milvus Hybrid Search",
            "category": "vector-db",
            "published_year": 2026,
            "content": "Hybrid search combines dense and sparse retrieval.",
            "embedding": _unit(3),
        },
    ]


def main() -> None:
    url = os.environ.get("QDRANT_URL", DEFAULT_QDRANT_URL)
    api_key = os.environ.get("QDRANT_API_KEY") or None
    store = QdrantDocumentStore(
        url=url,
        collection_name=COLLECTION,
        dim=DEFAULT_DIM,
        api_key=api_key,
    ).ensure_collection(recreate=True)
    try:
        store.insert(_docs())
        print(f"[insert] points={store.count()}")
        vec_filter = models.Filter(
            must=[models.FieldCondition(key="category", match=models.MatchValue(value="vector-db"))]
        )
        print(f"[query ] category == vector-db -> {[r['doc_id'] for r in store.query(vec_filter)]}")
        hits = store.search(_unit(1), top_k=2)
        print(
            "[search] unit(1) -> "
            + str([(h["doc_id"], round(h["score"], 4), h["title"]) for h in hits])
        )
        filtered = store.search(_unit(0), top_k=3, query_filter=vec_filter)
        print(f"[search] filtered -> {[h['doc_id'] for h in filtered]}")

        updated = dict(_docs()[2])
        updated.update(
            {
                "title": "Redis 7 In-Memory Store",
                "published_year": 2026,
                "embedding": _unit(5),
            }
        )
        store.upsert(updated)
        row = store.query(ids=[3])[0]
        print(
            f"[upsert] doc_id=3 -> title={row['title']!r} year={row['published_year']} "
            f"points={store.count()}"
        )

        store.delete(ids=[4])
        kv_filter = models.Filter(
            must=[models.FieldCondition(key="category", match=models.MatchValue(value="kv"))]
        )
        store.delete(query_filter=kv_filter)
        print(f"[delete] after delete doc_id=4 and category=kv -> points={store.count()}")
    finally:
        store.drop()


if __name__ == "__main__":
    main()