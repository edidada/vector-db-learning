"""基于 Qdrant 的文档向量库最小示例（与 store.DocumentStore 的 Milvus 版本对照）。

RDBMS / Milvus / Qdrant 概念对照：
  table / collection   -> collection（Qdrant 的 collection 也固定向量维度与距离）
  row / entity         -> point（id + vector + payload）
  column / field       -> payload 字段（无固定 schema，可动态添加；建议给过滤字段建 payload index）
  WHERE / filter_expr  -> models.Filter（must / should / must_not + FieldCondition）
  ORDER BY 距离        -> query_points / search，返回 Top-K 与 score

Qdrant 的过滤不是 SQL 字符串，而是 JSON 结构的 Filter 对象；本适配器直接接受 models.Filter。
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from qdrant_client import QdrantClient, models

DEFAULT_QDRANT_URL = "http://127.0.0.1:6333"
DEFAULT_COLLECTION = "kb_docs_qdrant"
DEFAULT_DIM = 8
DEFAULT_METRIC = "COSINE"


def _to_distance(metric_type: str) -> models.Distance:
    mapping = {
        "COSINE": models.Distance.COSINE,
        "EUCLID": models.Distance.EUCLID,
        "DOT": models.Distance.DOT,
    }
    key = metric_type.upper()
    if key not in mapping:
        raise ValueError(f"unsupported metric_type: {metric_type}")
    return mapping[key]


class QdrantDocumentStore:
    """把 QdrantClient 封装成与 Milvus DocumentStore 类似的最小 DAO。"""

    def __init__(
        self,
        url: str = DEFAULT_QDRANT_URL,
        collection_name: str = DEFAULT_COLLECTION,
        dim: int = DEFAULT_DIM,
        metric_type: str = DEFAULT_METRIC,
        api_key: str | None = None,
        timeout: float = 30.0,
        client: QdrantClient | None = None,
    ) -> None:
        self.url = url
        self.collection_name = collection_name
        self.dim = dim
        self.metric_type = metric_type
        if client is None:
            client = QdrantClient(url=url, api_key=api_key or None, timeout=timeout)
        self.client = client

    # ------------------------------------------------------------------ DDL
    def _exists(self) -> bool:
        names = {c.name for c in self.client.get_collections().collections}
        return self.collection_name in names

    def ensure_collection(self, recreate: bool = False) -> "QdrantDocumentStore":
        """相当于 CREATE TABLE IF NOT EXISTS；recreate=True 相当于 DROP + CREATE。"""
        if self._exists():
            if not recreate:
                return self
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.dim,
                distance=_to_distance(self.metric_type),
            ),
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=200),
        )
        # payload index：加速 WHERE category = ... / published_year >= ...
        self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="category",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="published_year",
            field_schema=models.PayloadSchemaType.INTEGER,
        )
        return self

    def drop(self) -> None:
        """相当于 DROP TABLE。"""
        if self._exists():
            self.client.delete_collection(self.collection_name)

    def describe(self) -> dict:
        """返回维度、距离、点数与 payload 索引信息。"""
        info = self.client.get_collection(self.collection_name)
        vectors = info.config.params.vectors
        if isinstance(vectors, dict):
            vectors = next(iter(vectors.values()))
        if isinstance(vectors, dict):
            dim = vectors.get("size")
            distance = vectors.get("distance")
        else:
            dim = getattr(vectors, "size", None)
            distance = getattr(vectors, "distance", None)
        schema = getattr(info, "payload_schema", None) or {}
        return {
            "status": str(info.status),
            "points_count": info.points_count,
            "dim": dim,
            "distance": str(distance),
            "payload_schema": sorted(schema.keys()),
        }

    # ------------------------------------------------------------------ DML
    @staticmethod
    def _to_point(row: dict[str, Any]) -> models.PointStruct:
        embedding = [float(x) for x in row["embedding"]]
        payload = {
            key: value
            for key, value in row.items()
            if key not in ("doc_id", "embedding")
        }
        return models.PointStruct(
            id=int(row["doc_id"]),
            vector=embedding,
            payload=payload,
        )

    def insert(self, rows: Sequence[dict[str, Any]]) -> Any:
        """写入点；Qdrant 的 upsert 语义为主键冲突覆盖（没有独立 INSERT 报错语义）。"""
        points = [self._to_point(row) for row in rows]
        return self.client.upsert(
            self.collection_name,
            points=points,
            wait=True,
        )

    def upsert(self, row: dict[str, Any]) -> Any:
        """按 point id 覆盖整行（等价 INSERT ... ON CONFLICT DO UPDATE）。"""
        return self.client.upsert(
            self.collection_name,
            points=[self._to_point(row)],
            wait=True,
        )

    def delete(
        self,
        ids: Sequence[int] | None = None,
        query_filter: models.Filter | None = None,
    ) -> Any:
        """按 point id 列表或 Qdrant Filter 删除。"""
        if ids is not None:
            selector: Any = models.PointIdsList(points=[int(i) for i in ids])
        elif query_filter is not None:
            selector = models.FilterSelector(filter=query_filter)
        else:
            raise ValueError("delete 需要 ids 或 query_filter 之一")
        return self.client.delete(
            self.collection_name,
            points_selector=selector,
            wait=True,
        )

    # ------------------------------------------------------------------ DQL
    def query(
        self,
        query_filter: models.Filter | None = None,
        ids: Sequence[int] | None = None,
        output_fields: Sequence[str] | None = None,
        limit: int = 100,
    ) -> list[dict]:
        """标量过滤查询（scroll / retrieve），不计算向量距离。"""
        if ids is not None:
            points = self.client.retrieve(
                self.collection_name,
                ids=[int(i) for i in ids],
                with_payload=True,
                with_vectors=False,
            )
        else:
            points, _ = self.client.scroll(
                self.collection_name,
                scroll_filter=query_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        rows: list[dict] = []
        for point in points:
            payload = dict(point.payload or {})
            if output_fields:
                payload = {k: v for k, v in payload.items() if k in output_fields}
            rows.append({"doc_id": int(point.id), **payload})
        return rows

    def count(self, query_filter: models.Filter | None = None) -> int:
        """等价 SELECT COUNT(*)。"""
        result = self.client.count(
            self.collection_name,
            count_filter=query_filter,
            exact=True,
        )
        return int(result.count)

    def search(
        self,
        query_vector: Iterable[float],
        top_k: int = 3,
        query_filter: models.Filter | None = None,
        output_fields: Sequence[str] | None = None,
    ) -> list[dict]:
        """向量检索 Top-K，可带 Qdrant Filter。"""
        vector = [float(x) for x in query_vector]
        if len(vector) != self.dim:
            raise ValueError(
                f"query vector dim {len(vector)} != collection dim {self.dim}"
            )
        response = self.client.query_points(
            self.collection_name,
            query=vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
        hits: list[dict] = []
        for point in response.points:
            payload = dict(point.payload or {})
            if output_fields:
                payload = {k: v for k, v in payload.items() if k in output_fields}
            hits.append(
                {
                    "doc_id": int(point.id),
                    "score": float(point.score),
                    **payload,
                }
            )
        return hits