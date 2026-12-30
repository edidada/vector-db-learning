"""针对真实 Qdrant 服务的集成测试（GitHub Actions 的 qdrant-ci.yml 中先部署 Qdrant 再运行）。

未设置 QDRANT_URL（例如默认 Milvus CI）时，tests/conftest.py 会忽略本文件。
"""

from __future__ import annotations

import uuid

import pytest

pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient, models  # noqa: E402

from vector_db_learning.qdrant_store import QdrantDocumentStore  # noqa: E402

from conftest import DIM, QDRANT_API_KEY, QDRANT_URL, unit  # noqa: E402


def _eq_filter(key: str, value) -> models.Filter:
    return models.Filter(
        must=[models.FieldCondition(key=key, match=models.MatchValue(value=value))]
    )


@pytest.fixture
def qdrant_store():
    name = f"test_kb_docs_qdrant_{uuid.uuid4().hex[:8]}"
    s = QdrantDocumentStore(
        url=QDRANT_URL,
        collection_name=name,
        dim=DIM,
        api_key=QDRANT_API_KEY,
    )
    s.ensure_collection()
    try:
        yield s
    finally:
        s.drop()


@pytest.fixture
def loaded_qdrant_store(qdrant_store: QdrantDocumentStore, docs: list[dict]):
    qdrant_store.insert(docs)
    return qdrant_store


def test_collection_schema_and_payload_index(qdrant_store: QdrantDocumentStore) -> None:
    info = qdrant_store.describe()
    assert info["dim"] == DIM
    assert "cosine" in info["distance"].lower()
    assert "category" in info["payload_schema"]
    assert "published_year" in info["payload_schema"]


def test_insert_and_count(loaded_qdrant_store: QdrantDocumentStore) -> None:
    assert loaded_qdrant_store.count() == 4
    assert loaded_qdrant_store.count(_eq_filter("category", "vector-db")) == 2


def test_query_with_filter_and_primary_key(loaded_qdrant_store: QdrantDocumentStore) -> None:
    where = models.Filter(
        must=[
            models.FieldCondition(key="category", match=models.MatchValue(value="vector-db")),
            models.FieldCondition(key="published_year", range=models.Range(gte=2025)),
        ]
    )
    rows = loaded_qdrant_store.query(query_filter=where)
    assert {r["doc_id"] for r in rows} == {2, 4}

    row = loaded_qdrant_store.query(ids=[1])
    assert len(row) == 1
    assert row[0]["title"] == "PostgreSQL MVCC"


def test_query_range_filter(loaded_qdrant_store: QdrantDocumentStore) -> None:
    where = models.Filter(
        must=[models.FieldCondition(key="published_year", range=models.Range(gte=2025))]
    )
    rows = loaded_qdrant_store.query(query_filter=where, output_fields=["title"])
    assert {r["doc_id"] for r in rows} == {2, 4}
    assert all("category" not in r for r in rows)


def test_vector_search_returns_nearest_neighbor(
    loaded_qdrant_store: QdrantDocumentStore,
) -> None:
    hits = loaded_qdrant_store.search(unit(1), top_k=2)
    assert len(hits) == 2
    assert hits[0]["doc_id"] == 2
    assert hits[0]["score"] > 0.99
    assert hits[0]["title"] == "Milvus HNSW Index"


def test_filtered_search_only_returns_matching_rows(
    loaded_qdrant_store: QdrantDocumentStore,
) -> None:
    hits = loaded_qdrant_store.search(
        unit(0),
        top_k=3,
        query_filter=_eq_filter("category", "vector-db"),
    )
    assert {h["doc_id"] for h in hits} == {2, 4}
    assert all(h["category"] == "vector-db" for h in hits)


def test_upsert_is_insert_on_conflict(loaded_qdrant_store: QdrantDocumentStore) -> None:
    updated = {
        "doc_id": 3,
        "title": "Redis 7 In-Memory Store",
        "category": "kv",
        "published_year": 2026,
        "content": "Updated row via upsert.",
        "embedding": unit(5),
    }
    loaded_qdrant_store.upsert(updated)

    assert loaded_qdrant_store.count() == 4
    row = loaded_qdrant_store.query(ids=[3])[0]
    assert row["title"] == "Redis 7 In-Memory Store"
    assert row["published_year"] == 2026

    hits = loaded_qdrant_store.search(unit(5), top_k=1)
    assert hits[0]["doc_id"] == 3


def test_delete_by_ids_and_filter(loaded_qdrant_store: QdrantDocumentStore) -> None:
    loaded_qdrant_store.delete(ids=[1])
    assert loaded_qdrant_store.count() == 3
    assert loaded_qdrant_store.query(ids=[1]) == []

    loaded_qdrant_store.delete(query_filter=_eq_filter("category", "kv"))
    assert loaded_qdrant_store.count() == 2
    assert loaded_qdrant_store.query(ids=[3]) == []


def test_client_side_dimension_guard(loaded_qdrant_store: QdrantDocumentStore) -> None:
    with pytest.raises(ValueError, match="dim"):
        loaded_qdrant_store.search([1.0, 0.0, 0.0], top_k=1)


def test_server_rejects_wrong_dimension(qdrant_store: QdrantDocumentStore) -> None:
    bad = {
        "doc_id": 99,
        "title": "bad vector",
        "category": "x",
        "published_year": 2026,
        "content": "wrong dimension",
        "embedding": [0.1, 0.2, 0.3],
    }
    with pytest.raises(Exception) as excinfo:
        qdrant_store.insert([bad])
    assert "dim" in str(excinfo.value).lower()


@pytest.mark.skipif(
    not QDRANT_API_KEY,
    reason="Qdrant API key auth is disabled when QDRANT_API_KEY is not set",
)
def test_requires_api_key_when_auth_enabled() -> None:
    """服务端配置 API key 时，不带凭据的客户端必须被拒绝。"""
    with pytest.raises(Exception):
        client = QdrantClient(url=QDRANT_URL, timeout=5)
        client.get_collections()