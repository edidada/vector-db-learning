"""最小可运行示例：建表 -> 插入 -> 查询 -> 向量检索 -> 更新 -> 删除。

每一步都标注了等价的 SQL 写法，完整对照见 docs/vector-db-vs-rdbms.md。

运行方式：
    MILVUS_URI=http://127.0.0.1:19530 python -m vector_db_learning.demo
"""

from __future__ import annotations

import os

from .store import DEFAULT_DIM, DEFAULT_URI, DocumentStore

COLLECTION = "kb_docs_demo"
DIM = DEFAULT_DIM


def unit(index: int, dim: int = DIM) -> list[float]:
    """构造第 index 维为 1 的单位向量，便于人工核对检索结果。"""
    vec = [0.0] * dim
    vec[index % dim] = 1.0
    return vec


SAMPLE_DOCS = [
    {
        "doc_id": 1,
        "title": "PostgreSQL MVCC",
        "category": "rdbms",
        "published_year": 2024,
        "content": "Relational databases use WAL and MVCC for transaction isolation.",
        "embedding": unit(0),
    },
    {
        "doc_id": 2,
        "title": "Milvus HNSW Index",
        "category": "vector-db",
        "published_year": 2025,
        "content": "HNSW is a graph-based approximate nearest neighbor index.",
        "embedding": unit(1),
    },
    {
        "doc_id": 3,
        "title": "Redis In-Memory Store",
        "category": "kv",
        "published_year": 2023,
        "content": "Redis keeps data in memory for low-latency access.",
        "embedding": unit(2),
    },
    {
        "doc_id": 4,
        "title": "Milvus Hybrid Search",
        "category": "vector-db",
        "published_year": 2026,
        "content": "Hybrid search combines dense vectors with BM25 sparse retrieval.",
        "embedding": unit(3),
    },
]


def main() -> None:
    uri = os.environ.get("MILVUS_URI", DEFAULT_URI)
    # 服务端开启鉴权时：export MILVUS_TOKEN=root:<密码>（或 MILVUS_USER/MILVUS_PASSWORD）
    store = DocumentStore(
        uri=uri,
        collection_name=COLLECTION,
        dim=DIM,
        token=os.environ.get("MILVUS_TOKEN") or None,
        user=os.environ.get("MILVUS_USER") or None,
        password=os.environ.get("MILVUS_PASSWORD") or None,
    )
    store.ensure_collection(recreate=True)

    try:
        # INSERT INTO kb_docs_demo VALUES (...);
        store.insert(SAMPLE_DOCS)
        print(f"[insert] total rows = {store.count()}")

        # SELECT doc_id, title FROM kb_docs_demo WHERE category = 'vector-db';
        rows = store.query('category == "vector-db"', output_fields=["doc_id", "title"])
        print(f"[query ] category == vector-db -> {rows}")

        # SELECT ... ORDER BY embedding <=> :q LIMIT 2;（余弦相似度越高越近）
        hits = store.search(unit(1), top_k=2)
        print(f"[search] nearest to unit(1) -> {hits}")

        # 带标量过滤的向量检索：WHERE category = 'vector-db' ORDER BY distance LIMIT 3
        filtered = store.search(unit(0), top_k=3, filter_expr='category == "vector-db"')
        print(f"[search] filtered category == vector-db -> {filtered}")

        # INSERT ... ON CONFLICT (doc_id) DO UPDATE（整行覆盖）
        updated = dict(SAMPLE_DOCS[2])
        updated.update(
            {
                "title": "Redis 7 In-Memory Store",
                "published_year": 2026,
                "content": "Updated row via upsert.",
                "embedding": unit(5),
            }
        )
        store.upsert(updated)
        refreshed = store.query(ids=[3], output_fields=["doc_id", "title", "published_year"])
        print(f"[upsert] doc_id=3 -> {refreshed}, total rows = {store.count()}")

        # DELETE FROM kb_docs_demo WHERE doc_id = 4;
        store.delete(ids=[4])
        print(f"[delete] after deleting doc_id=4, total rows = {store.count()}")
    finally:
        store.drop()


if __name__ == "__main__":
    main()