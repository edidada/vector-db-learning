"""基于 Milvus 的文档向量库最小示例（面向有 RDBMS 背景的读者）。

SQL 概念与 Milvus 概念的对照见 docs/vector-db-vs-rdbms.md：
  table          -> collection
  row            -> entity
  column         -> field（向量字段是 FLOAT_VECTOR，维度固定）
  WHERE          -> filter expression
  ORDER BY 距离  -> search(limit=k)，近似 Top-K

注意：这不是 ORM。Milvus 没有 JOIN、没有跨行多语句事务，也没有通用 SQL。
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from pymilvus import DataType, MilvusClient

DEFAULT_URI = "http://127.0.0.1:19530"
DEFAULT_COLLECTION = "kb_docs"
DEFAULT_DIM = 8
DEFAULT_METRIC = "COSINE"


class DocumentStore:
    """把 MilvusClient 封装成一个类似“单表 DAO”的最小示例。"""

    def __init__(
        self,
        uri: str = DEFAULT_URI,
        collection_name: str = DEFAULT_COLLECTION,
        dim: int = DEFAULT_DIM,
        metric_type: str = DEFAULT_METRIC,
        consistency_level: str = "Strong",
        token: str | None = None,
        user: str | None = None,
        password: str | None = None,
        client: MilvusClient | None = None,
    ) -> None:
        """token 传 "user:password"（等价于 Milvus 的 token 鉴权）；user/password 单独传也可。
        服务端未开启鉴权（common.security.authorizationEnabled=false）时三者都不传即可。"""
        self.uri = uri
        self.collection_name = collection_name
        self.dim = dim
        self.metric_type = metric_type
        self.consistency_level = consistency_level
        if client is None:
            auth: dict[str, str] = {}
            if token:
                auth["token"] = token
            elif user:
                auth["user"] = user
                auth["password"] = password or ""
            client = MilvusClient(uri=uri, **auth)
        self.client = client

    # ------------------------------------------------------------------ DDL
    def ensure_collection(self, recreate: bool = False) -> "DocumentStore":
        """相当于 CREATE TABLE IF NOT EXISTS；recreate=True 相当于 DROP + CREATE。"""
        if self.client.has_collection(self.collection_name):
            if not recreate:
                return self
            self.client.drop_collection(self.collection_name)

        schema = self.client.create_schema(enable_dynamic_field=False, auto_id=False)
        schema.add_field("doc_id", DataType.INT64, is_primary=True)
        schema.add_field("title", DataType.VARCHAR, max_length=128)
        schema.add_field("category", DataType.VARCHAR, max_length=64)
        schema.add_field("published_year", DataType.INT64)
        schema.add_field("content", DataType.VARCHAR, max_length=1024)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.dim)

        index_params = self.client.prepare_index_params()
        # 向量索引：HNSW（近似最近邻，相当于“向量列上的索引”）
        index_params.add_index(
            field_name="embedding",
            index_type="HNSW",
            metric_type=self.metric_type,
            params={"M": 16, "efConstruction": 200},
        )
        # 标量索引：INVERTED（类似 RDBMS 的普通二级索引，加速 WHERE category == 'xxx'）
        index_params.add_index(
            field_name="category",
            index_type="INVERTED",
            index_name="idx_category",
        )

        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
            consistency_level=self.consistency_level,
        )
        return self

    def drop(self) -> None:
        """相当于 DROP TABLE。"""
        if self.client.has_collection(self.collection_name):
            self.client.drop_collection(self.collection_name)

    def describe(self) -> dict:
        """相当于 DESCRIBE TABLE / information_schema.columns。"""
        return self.client.describe_collection(self.collection_name)

    # ------------------------------------------------------------------ DML
    def insert(self, rows: Sequence[dict[str, Any]]) -> dict:
        """相当于 INSERT INTO ... VALUES (...)。rows 里必须带齐所有字段（含 embedding）。"""
        return self.client.insert(self.collection_name, list(rows))

    def upsert(self, row: dict[str, Any]) -> dict:
        """相当于 INSERT ... ON CONFLICT (doc_id) DO UPDATE，整行覆盖。"""
        return self.client.upsert(self.collection_name, [row])

    def delete(self, ids: Sequence[int] | None = None, filter_expr: str = "") -> dict:
        """相当于 DELETE FROM ... WHERE ...；ids 和 filter_expr 二选一。"""
        if ids is not None:
            return self.client.delete(self.collection_name, ids=list(ids))
        if not filter_expr:
            raise ValueError("delete 需要 ids 或 filter_expr 之一")
        return self.client.delete(self.collection_name, filter=filter_expr)

    # ------------------------------------------------------------------ DQL
    def query(
        self,
        filter_expr: str = "",
        ids: Sequence[int] | None = None,
        output_fields: Sequence[str] | None = None,
        limit: int = 100,
    ) -> list[dict]:
        """相当于 SELECT ... WHERE ...，只做标量过滤，不计算向量距离。"""
        fields = list(output_fields) if output_fields else [
            "doc_id",
            "title",
            "category",
            "published_year",
        ]
        if ids is not None:
            return self.client.query(
                self.collection_name,
                ids=list(ids),
                output_fields=fields,
                limit=limit,
            )
        return self.client.query(
            self.collection_name,
            filter=filter_expr,
            output_fields=fields,
            limit=limit,
        )

    def count(self, filter_expr: str = "") -> int:
        """相当于 SELECT COUNT(*) FROM ... WHERE ..."""
        rows = self.client.query(
            self.collection_name,
            filter=filter_expr,
            output_fields=["count(*)"],
        )
        return int(rows[0]["count(*)"])

    def search(
        self,
        query_vector: Iterable[float],
        top_k: int = 3,
        filter_expr: str = "",
        output_fields: Sequence[str] | None = None,
    ) -> list[dict]:
        """相当于 ORDER BY embedding <-> :q LIMIT k（近似 Top-K，受索引与召回率影响）。"""
        vector = [float(x) for x in query_vector]
        if len(vector) != self.dim:
            raise ValueError(
                f"query vector dim {len(vector)} != collection dim {self.dim}"
            )
        results = self.client.search(
            collection_name=self.collection_name,
            data=[vector],
            anns_field="embedding",
            limit=top_k,
            filter=filter_expr,
            output_fields=list(output_fields) if output_fields else [
                "title",
                "category",
                "published_year",
            ],
            search_params={
                "metric_type": self.metric_type,
                "params": {"ef": max(64, top_k * 4)},
            },
        )
        hits: list[dict] = []
        for hit in results[0]:
            entity = hit["entity"] if "entity" in hit else {}
            # pymilvus 3.x 的 Hit 把主键直接放在主键字段名（doc_id）下；
            # 2.x 旧格式是 "id"，这里两种都兼容。
            doc_id = hit.get("doc_id")
            if doc_id is None:
                doc_id = hit.get("id")
            hits.append({"doc_id": doc_id, "score": hit["distance"], **entity})
        return hits