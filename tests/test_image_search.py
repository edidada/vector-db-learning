"""图片向量检索集成测试：原图存本地文件、向量与 URI 存 Milvus。

运行环境：
  - 默认 CI：LocalFileStore 写 pytest tmp_path，不依赖 MinIO/S3。
  - 需要 Milvus（GitHub Actions 部署 / WSL 实例），鉴权开启时通过 MILVUS_TOKEN 提供凭据。
"""

from __future__ import annotations

import hashlib
import io
import uuid

import pytest
from PIL import Image

from vector_db_learning.image_demo import make_test_images, make_variant
from vector_db_learning.image_search import (
    IMAGE_DIM,
    ImageSearch,
    LocalFileStore,
    image_to_embedding,
)

from conftest import MILVUS_PASSWORD, MILVUS_TOKEN, MILVUS_URI, MILVUS_USER  # noqa: E402


@pytest.fixture
def image_search(tmp_path):
    name = f"test_images_{uuid.uuid4().hex[:8]}"
    s = ImageSearch(
        uri=MILVUS_URI,
        collection_name=name,
        storage=LocalFileStore(tmp_path / "objects"),
        token=MILVUS_TOKEN,
        user=MILVUS_USER,
        password=MILVUS_PASSWORD,
    )
    s.ensure_collection()
    try:
        yield s
    finally:
        s.drop()


def _ingest_four(s: ImageSearch) -> dict[str, bytes]:
    images = make_test_images()
    items = [
        (idx, label, data, f"{label}.png")
        for idx, (label, data) in enumerate(images.items(), start=1)
    ]
    res = s.ingest(items)
    assert res["insert_count"] == 4
    assert s.count() == 4
    return images


def test_image_ingest_embedding_and_metadata(image_search: ImageSearch) -> None:
    images = _ingest_four(image_search)

    # 向量确实是 192 维、归一化到 [-1,1]，且对同一张图确定性一致
    vec = image_to_embedding(images["red_circle"])
    assert len(vec) == IMAGE_DIM == 192
    assert all(-1.0 <= x <= 1.0 for x in vec)
    assert vec == image_to_embedding(images["red_circle"])

    rows = image_search.client.query(
        image_search.collection_name,
        filter='label == "red_circle"',
        output_fields=["image_id", "label", "filename", "sha256", "uri"],
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["filename"] == "red_circle.png"
    assert row["sha256"] == hashlib.sha256(images["red_circle"]).hexdigest()
    assert row["uri"].startswith("file://")
    # Milvus 里只保存 URI 指向的文件，而不是图片二进制本身
    assert image_search.fetch(row["uri"]) == images["red_circle"]


def test_image_search_matches_variant_and_fetches_original(image_search: ImageSearch) -> None:
    images = _ingest_four(image_search)
    query = make_variant(images["red_circle"])

    hits = image_search.search_image(query, top_k=3)
    assert len(hits) == 3

    # 变体图（放大 + 提亮 + JPEG 有损）仍应检索回 red_circle 原图
    assert hits[0]["image_id"] == 1
    assert hits[0]["label"] == "red_circle"
    assert hits[0]["score"] > 0.95
    assert hits[0]["score"] > hits[1]["score"]

    # 命中后按 URI 从本地文件存储取回原图，字节与 sha256 与入库时一致
    fetched = image_search.fetch(hits[0]["uri"])
    assert fetched == images["red_circle"]
    assert hashlib.sha256(fetched).hexdigest() == hits[0]["sha256"]


def test_filtered_image_search_only_returns_matching_label(image_search: ImageSearch) -> None:
    images = _ingest_four(image_search)
    query = make_variant(images["blue_square"])

    hits = image_search.search_image(
        query, top_k=3, filter_expr='label == "blue_square"'
    )
    assert len(hits) == 1
    assert hits[0]["label"] == "blue_square"
    assert hits[0]["image_id"] == 2

    # 不加过滤时，蓝色变体查询也应命中蓝色原图
    hits_all = image_search.search_image(query, top_k=2)
    assert hits_all[0]["image_id"] == 2


def test_local_file_store_roundtrip_and_scheme_guard(tmp_path):
    store = LocalFileStore(tmp_path / "objects")
    uri = store.put("../../evil/x.png", b"hello-image-bytes")
    assert uri.startswith("file://")
    # key 只取文件名部分（x.png），不会写到 root 之外
    assert (tmp_path / "objects" / "x.png").read_bytes() == b"hello-image-bytes"
    assert store.get(uri) == b"hello-image-bytes"
    with pytest.raises(ValueError, match="scheme"):
        store.get("s3://bucket/x.png")