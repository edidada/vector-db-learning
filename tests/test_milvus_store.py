"""针对真实 Milvus standalone 的集成测试（GitHub Actions 中先部署 Milvus 再运行）。

测试重点：
  1. DDL：collection schema / 标量索引 / 向量索引
  2. DML：insert / upsert / delete
  3. DQL：query（标量过滤，等价 SQL WHERE）、count(*)（等价 SQL COUNT(*)）
  4. 向量检索：search、带过滤条件的 search
  5. 约束：查询维度校验、服务端 schema 维度校验
"""

from __future__ import annotations

import pytest
from pymilvus import MilvusClient

from vector_db_learning.store import DocumentStore

from conftest import MILVUS_TOKEN, unit  # noqa: E402  (pytest 会把 tests 目录加入 sys.path)


def test_schema_fields_created(store: DocumentStore) -> None:
    info = store.describe()
    field_names = {f["name"] for f in info["fields"]}
    assert {
        "doc_id",
        "title",
        "category",
        "published_year",
        "content",
        "embedding",
    } <= field_names


def test_insert_and_count(loaded_store: DocumentStore) -> None:
    # SELECT COUNT(*) FROM ...;
    assert loaded_store.count() == 4
    # SELECT COUNT(*) FROM ... WHERE category = 'vector-db';
    assert loaded_store.count('category == "vector-db"') == 2


def test_query_with_where_and_primary_key(loaded_store: DocumentStore) -> None:
    # SELECT * FROM ... WHERE category = 'vector-db' AND published_year >= 2025;
    rows = loaded_store.query('category == "vector-db" and published_year >= 2025')
    assert {r["doc_id"] for r in rows} == {2, 4}

    # SELECT * FROM ... WHERE doc_id IN (1);
    row = loaded_store.query(ids=[1])
    assert len(row) == 1
    assert row[0]["title"] == "PostgreSQL MVCC"


def test_query_prefix_like(loaded_store: DocumentStore) -> None:
    # SELECT * FROM ... WHERE title LIKE 'Milvus%';（Milvus 只支持前缀匹配）
    rows = loaded_store.query('title like "Milvus%"')
    assert {r["doc_id"] for r in rows} == {2, 4}


def test_vector_search_returns_nearest_neighbor(loaded_store: DocumentStore) -> None:
    # ORDER BY embedding <=> unit(1) LIMIT 2
    hits = loaded_store.search(unit(1), top_k=2)
    assert len(hits) == 2
    assert hits[0]["doc_id"] == 2
    assert hits[0]["score"] > 0.99
    assert hits[0]["title"] == "Milvus HNSW Index"


def test_filtered_search_only_returns_matching_rows(loaded_store: DocumentStore) -> None:
    # WHERE category = 'vector-db' ORDER BY embedding <=> unit(0) LIMIT 3
    hits = loaded_store.search(
        unit(0), top_k=3, filter_expr='category == "vector-db"'
    )
    assert {h["doc_id"] for h in hits} == {2, 4}
    assert all(h["category"] == "vector-db" for h in hits)


def test_upsert_is_insert_on_conflict(loaded_store: DocumentStore) -> None:
    updated = {
        "doc_id": 3,
        "title": "Redis 7 In-Memory Store",
        "category": "kv",
        "published_year": 2026,
        "content": "Updated row via upsert.",
        "embedding": unit(5),
    }
    loaded_store.upsert(updated)

    # 行数不变，主键冲突被覆盖
    assert loaded_store.count() == 4
    row = loaded_store.query(ids=[3])[0]
    assert row["title"] == "Redis 7 In-Memory Store"
    assert row["published_year"] == 2026

    # 覆盖后的向量也立即生效（Strong 一致性：insert 后立刻可查）
    hits = loaded_store.search(unit(5), top_k=1)
    assert hits[0]["doc_id"] == 3


def test_delete_by_ids_and_filter(loaded_store: DocumentStore) -> None:
    # DELETE FROM ... WHERE doc_id = 1;
    loaded_store.delete(ids=[1])
    assert loaded_store.count() == 3

    # DELETE FROM ... WHERE category = 'kv';
    loaded_store.delete(filter_expr='category == "kv"')
    assert loaded_store.count() == 2
    assert loaded_store.query(ids=[3]) == []


def test_client_side_dimension_guard(loaded_store: DocumentStore) -> None:
    with pytest.raises(ValueError, match="dim"):
        loaded_store.search([1.0, 0.0, 0.0], top_k=1)


def test_server_rejects_wrong_dimension(store: DocumentStore) -> None:
    bad = {
        "doc_id": 99,
        "title": "bad vector",
        "category": "x",
        "published_year": 2026,
        "content": "wrong dimension",
        "embedding": [0.1, 0.2, 0.3],
    }
    with pytest.raises(Exception) as excinfo:
        store.insert([bad])
    assert "dim" in str(excinfo.value).lower()


@pytest.mark.skipif(
    not MILVUS_TOKEN,
    reason="Milvus authorization is disabled when MILVUS_TOKEN is not set",
)
def test_requires_credentials_when_authorization_enabled(milvus_uri: str) -> None:
    """服务端开启鉴权（common.security.authorizationEnabled=true）时，无凭据连接必须被拒绝。"""
    with pytest.raises(Exception):
        client = MilvusClient(uri=milvus_uri, timeout=5)
        client.list_collections()