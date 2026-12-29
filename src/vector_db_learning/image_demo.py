"""图片向量检索端到端演示（CI 中在 Milvus 部署后运行）。

运行：
    MILVUS_TOKEN=root:<密码> MILVUS_URI=http://127.0.0.1:19530 python -m vector_db_learning.image_demo
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import tempfile

from PIL import Image, ImageDraw

from .image_search import ImageSearch, LocalFileStore
from .store import DEFAULT_URI

COLLECTION = "image_assets_demo"


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_test_images() -> dict[str, bytes]:
    """生成 4 张不同主色/构图的小图（离线、确定性，无需下载素材）。"""
    size = (96, 96)

    red = Image.new("RGB", size, (220, 40, 40))
    ImageDraw.Draw(red).ellipse((24, 24, 72, 72), fill=(255, 255, 255))

    blue = Image.new("RGB", size, (30, 80, 220))
    ImageDraw.Draw(blue).rectangle((24, 24, 72, 72), fill=(255, 230, 40))

    green = Image.new("RGB", size, (30, 170, 70))
    d = ImageDraw.Draw(green)
    for i in range(-96, 96, 24):
        d.line((i, 0, i + 96, 96), fill=(255, 255, 255), width=6)

    dark = Image.new("RGB", size, (20, 20, 20))
    d = ImageDraw.Draw(dark)
    for y in range(16, 96, 24):
        d.rectangle((8, y, 88, y + 10), fill=(255, 140, 0))

    return {
        "red_circle": _png(red),
        "blue_square": _png(blue),
        "green_stripes": _png(green),
        "orange_bars": _png(dark),
    }


def make_variant(image_bytes: bytes) -> bytes:
    """模拟用户上传的“同一张图的变体”：放大 + 轻微提亮 + JPEG 有损压缩。"""
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = img.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)
        img = Image.eval(img, lambda v: min(255, int(v * 1.05) + 2))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        return buf.getvalue()


def main() -> None:
    uri = os.environ.get("MILVUS_URI", DEFAULT_URI)
    token = os.environ.get("MILVUS_TOKEN") or None
    user = os.environ.get("MILVUS_USER") or None
    password = os.environ.get("MILVUS_PASSWORD") or None
    tmp_root = tempfile.mkdtemp(prefix="milvus-images-")
    try:
        search = ImageSearch(
            uri=uri,
            collection_name=COLLECTION,
            storage=LocalFileStore(os.path.join(tmp_root, "objects")),
            token=token,
            user=user,
            password=password,
        ).ensure_collection(recreate=True)
        try:
            images = make_test_images()
            items = [
                (idx, label, data, f"{label}.png")
                for idx, (label, data) in enumerate(images.items(), start=1)
            ]
            search.ingest(items)
            print(f"[ingest] images stored in Milvus: {search.count()}")

            query = make_variant(images["red_circle"])
            hits = search.search_image(query, top_k=2)
            print(f"[search] query = red_circle variant (JPEG) -> top1 = {hits[0]}")
            print(f"[search] top2 = {hits[1]}")
            original = search.fetch(hits[0]["uri"])
            ok = hashlib.sha256(original).hexdigest() == hits[0]["sha256"]
            print(f"[fetch ] uri={hits[0]['uri']} bytes={len(original)} sha256_match={ok}")
        finally:
            search.drop()
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()