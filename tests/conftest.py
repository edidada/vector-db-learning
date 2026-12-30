"""pytest 公共 fixture：每个测试使用独立 collection，结束后清理。"""

from __future__ import annotations

import os
import uuid

import pytest

from vector_db_learning.store import DocumentStore

MILVUS_URI = os.environ.get("MILVUS_URI", "http://127.0.0.1:19530")
MILVUS_TOKEN = os.environ.get("MILVUS_TOKEN") or None
MILVUS_USER = os.environ.get("MILVUS_USER") or None
MILVUS_PASSWORD = os.environ.get("MILVUS_PASSWORD") or None
DIM = 8

QDRANT_URL = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY") or None

# 默认 Milvus CI 不部署 Qdrant，也不安装 qdrant-client；未设置 QDRANT_URL 时不收集 Qdrant 测试
collect_ignore: list[str] = []
if not os.environ.get("QDRANT_URL"):
    collect_ignore.append("test_qdrant_store.py")


def unit(index: int, dim: int = DIM) -> list[float]:
    """第 index 维为 1、其余为 0 的单位向量。"""
    vec = [0.0] * dim
    vec[index % dim] = 1.0
    return vec


@pytest.fixture(scope="session")
def milvus_uri() -> str:
    return MILVUS_URI


@pytest.fixture
def store(milvus_uri: str):
    """每个测试独立的空 collection（类似临时表）。"""
    name = f"test_kb_docs_{uuid.uuid4().hex[:8]}"
    s = DocumentStore(
        uri=milvus_uri,
        collection_name=name,
        dim=DIM,
        token=MILVUS_TOKEN,
        user=MILVUS_USER,
        password=MILVUS_PASSWORD,
    )
    s.ensure_collection()
    try:
        yield s
    finally:
        s.drop()


@pytest.fixture
def docs() -> list[dict]:
    return [
        {
            "doc_id": 1,
            "title": "PostgreSQL MVCC",
            "category": "rdbms",
            "published_year": 2024,
            "content": "Relational databases use WAL and MVCC for isolation.",
            "embedding": unit(0),
        },
        {
            "doc_id": 2,
            "title": "Milvus HNSW Index",
            "category": "vector-db",
            "published_year": 2025,
            "content": "HNSW is a graph-based ANN index.",
            "embedding": unit(1),
        },
        {
            "doc_id": 3,
            "title": "Redis In-Memory Store",
            "category": "kv",
            "published_year": 2023,
            "content": "Redis keeps data in memory.",
            "embedding": unit(2),
        },
        {
            "doc_id": 4,
            "title": "Milvus Hybrid Search",
            "category": "vector-db",
            "published_year": 2026,
            "content": "Hybrid search combines dense and sparse retrieval.",
            "embedding": unit(3),
        },
    ]


@pytest.fixture
def loaded_store(store: DocumentStore, docs: list[dict]) -> DocumentStore:
    store.insert(docs)
    return store