"""图片向量检索最小示例（CI 友好版）。

架构（与 docs/image-vector-search.md 对应）：
    原图文件 -> LocalFileStore（本地目录模拟对象存储，返回 file:// URI）
            -> image_to_embedding（Pillow 解码 + 8x8 RGB 网格特征，192 维）
            -> Milvus collection（image_id + label + filename + sha256 + uri + embedding，HNSW/COSINE）
    查询图 -> 同样编码 -> search Top-K -> 用命中行里的 uri 回 LocalFileStore 取回原图字节并校验 sha256

GitHub Actions 上没有 MinIO/S3，所以默认用 LocalFileStore 写 runner 本地临时目录（pytest tmp_path）；
生产环境可把 storage 换成 S3/OSS/MinIO 适配器（put/get 接口不变）。
"""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.parse import unquote, urlparse

from PIL import Image
from pymilvus import DataType, MilvusClient
from urllib.request import url2pathname

from .store import DEFAULT_URI

GRID = 8
IMAGE_DIM = GRID * GRID * 3  # 8x8 RGB 网格 = 192 维
DEFAULT_COLLECTION = "image_assets"


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class LocalFileStore:
    """用本地目录模拟对象存储；key 只取文件名部分，避免路径穿越。"""

    def __init__(self, root: str | os.PathLike) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, key: str, data: bytes) -> str:
        target = self.root / Path(key).name
        target.write_bytes(data)
        return target.as_uri()

    def get(self, uri: str) -> bytes:
        parsed = urlparse(uri)
        if parsed.scheme != "file":
            raise ValueError(f"unsupported uri scheme: {uri}")
        return Path(url2pathname(unquote(parsed.path))).read_bytes()


def image_to_embedding(image_bytes: bytes, grid: int = GRID) -> list[float]:
    """把图片压成 grid×grid 的 RGB 缩略网格并归一化到 [-1, 1]（确定性、离线、无模型下载）。

    同一张图经过缩放、JPEG 压缩、轻微亮度变化后余弦相似度仍接近 1；不同主色/构图的图差异明显。
    生产可替换为 CLIP / SigLIP 等真实图像 embedding 模型（只需保持输出维度与 collection 一致）。
    """
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB").resize((grid, grid), Image.Resampling.BILINEAR)
        raw = rgb.tobytes()
    return [b / 127.5 - 1.0 for b in raw]


class ImageSearch:
    """图片入库（原图进文件存储，向量进 Milvus）与检索（向量找 URI，再回文件存储取原图）。"""

    def __init__(
        self,
        uri: str = DEFAULT_URI,
        collection_name: str = DEFAULT_COLLECTION,
        storage: LocalFileStore | None = None,
        grid: int = GRID,
        metric_type: str = "COSINE",
        consistency_level: str = "Strong",
        token: str | None = None,
        user: str | None = None,
        password: str | None = None,
        client: MilvusClient | None = None,
    ) -> None:
        self.uri = uri
        self.collection_name = collection_name
        self.storage = storage if storage is not None else LocalFileStore("./image_storage")
        self.grid = grid
        self.dim = grid * grid * 3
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
    def ensure_collection(self, recreate: bool = False) -> "ImageSearch":
        if self.client.has_collection(self.collection_name):
            if not recreate:
                return self
            self.client.drop_collection(self.collection_name)

        schema = self.client.create_schema(enable_dynamic_field=False, auto_id=False)
        schema.add_field("image_id", DataType.INT64, is_primary=True)
        schema.add_field("label", DataType.VARCHAR, max_length=64)
        schema.add_field("filename", DataType.VARCHAR, max_length=128)
        schema.add_field("sha256", DataType.VARCHAR, max_length=64)
        schema.add_field("uri", DataType.VARCHAR, max_length=1024)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.dim)

        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type="HNSW",
            metric_type=self.metric_type,
            params={"M": 16, "efConstruction": 200},
        )
        index_params.add_index(
            field_name="label",
            index_type="INVERTED",
            index_name="idx_label",
        )
        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
            consistency_level=self.consistency_level,
        )
        return self

    def drop(self) -> None:
        if self.client.has_collection(self.collection_name):
            self.client.drop_collection(self.collection_name)

    # ------------------------------------------------------------------ ingest
    def ingest(self, items: Sequence[tuple[int, str, bytes, str]]) -> dict:
        """items: [(image_id, label, image_bytes, filename), ...]

        原图写入 LocalFileStore 得到 URI；只把向量、元数据和 URI 写进 Milvus。
        """
        rows: list[dict[str, Any]] = []
        for image_id, label, image_bytes, filename in items:
            uri = self.storage.put(f"{image_id}_{filename}", image_bytes)
            rows.append(
                {
                    "image_id": int(image_id),
                    "label": label,
                    "filename": filename,
                    "sha256": sha256_hex(image_bytes),
                    "uri": uri,
                    "embedding": image_to_embedding(image_bytes, self.grid),
                }
            )
        return self.client.insert(self.collection_name, rows)

    # ------------------------------------------------------------------ query
    def search_image(
        self,
        image_bytes: bytes,
        top_k: int = 3,
        filter_expr: str = "",
        output_fields: Sequence[str] | None = None,
    ) -> list[dict]:
        vector = image_to_embedding(image_bytes, self.grid)
        results = self.client.search(
            collection_name=self.collection_name,
            data=[vector],
            anns_field="embedding",
            limit=top_k,
            filter=filter_expr,
            output_fields=list(output_fields) if output_fields else [
                "label",
                "filename",
                "sha256",
                "uri",
            ],
            search_params={
                "metric_type": self.metric_type,
                "params": {"ef": max(64, top_k * 4)},
            },
        )
        hits: list[dict] = []
        for hit in results[0]:
            entity = hit["entity"] if "entity" in hit else {}
            image_id = hit.get("image_id")
            if image_id is None:
                image_id = hit.get("id")
            hits.append({"image_id": image_id, "score": hit["distance"], **entity})
        return hits

    def fetch(self, uri: str) -> bytes:
        """按检索命中的 URI 取回原始图片字节。"""
        return self.storage.get(uri)

    def count(self, filter_expr: str = "") -> int:
        rows = self.client.query(
            self.collection_name,
            filter=filter_expr,
            output_fields=["count(*)"],
        )
        return int(rows[0]["count(*)"])