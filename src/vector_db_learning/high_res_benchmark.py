"""高像素图片向量化与检索 benchmark：GZMH-GLAND（1024×1024 PNG）。

设计目标：
  - 默认 PR CI 不下载任何大数据集（见 docs/image-vector-search.md 的 4 张合成图测试）。
  - 本模块用于手动触发的高像素 benchmark（GitHub Actions workflow_dispatch / 本地 WSL）。

数据源：
  GZMH-GLAND V3（ScienceDB，DOI 10.57760/sciencedb.37165，CC BY 4.0）
  压缩包 2.68 GB，包含 img/{train,test}/*.png（1024×1024 PNG，1420 张）与 mask_color/ 掩码。
  为了不在 CI 下载完整 2.68 GB：通过 HTTP Range（remotezip）只读取 zip 中央目录和抽样的图片条目；
  也可用环境变量 GZMH_ZIP_PATH 指向本地已下载的 zip，用标准库 zipfile 读取。

向量化与检索：
  复用 ImageSearch/ LocalFileStore，grid=32 -> 32×32×3 = 3072 维 FLOAT_VECTOR，HNSW/COSINE；
  原图 PNG 留在本地 LocalFileStore 临时目录，Milvus 只存向量、split 标签、文件名、sha256、URI。
  对每张图做一次 1024×1024 JPEG(q=85) 变体查询，统计 Recall@1 / Recall@3、检索延迟 p50/p95 与
  按 URI 取回原图并校验 sha256 的成功数。
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import shutil
import statistics
import tempfile
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from urllib.parse import parse_qs, urlparse

from PIL import Image

from .image_search import ImageSearch, LocalFileStore
from .store import DEFAULT_URI

DEFAULT_DATASET_URL = (
    "https://download.scidb.cn/download"
    "?fileId=e7d29e0e928ce8fbc2cd734cdb9dbff7"
    "&path=/V3/GZMH_GLAND.zip&fileName=GZMH_GLAND.zip"
)
COLLECTION = "image_assets_gzhm_hi_res"


def list_image_entries(archive) -> list[str]:
    """列出压缩包内 img/ 下的 PNG 图片条目（不读取图片内容）。"""
    return sorted(
        info.filename
        for info in archive.infolist()
        if info.filename.startswith("img/") and info.filename.endswith(".png")
    )


def sample_entries(names: list[str], samples: int, seed: int = 42) -> list[str]:
    if samples <= 0:
        raise ValueError("samples must be positive")
    if samples >= len(names):
        return list(names)
    return sorted(random.Random(seed).sample(names, samples))


def make_query_variant(image_bytes: bytes, quality: int = 85) -> bytes:
    """把原图重编码为同尺寸 1024×1024 JPEG，模拟高像素有损查询。"""
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()


@contextmanager
def open_dataset_archive(url: str, local_path: str | None = None) -> Iterator[object]:
    if local_path:
        with zipfile.ZipFile(local_path) as archive:
            yield archive
        return
    # 延迟导入：默认 CI 只装 dev 依赖，不要求安装 remotezip
    from remotezip import RemoteZip

    with RemoteZip(url) as archive:
        yield archive


def _read_entry(archive, name: str) -> bytes:
    with archive.open(name) as fp:
        return fp.read()


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[int(round((len(ordered) - 1) * q))]


def dataset_id_from_url(url: str) -> str:
    parsed = urlparse(url)
    file_id = parse_qs(parsed.query).get("fileId", [""])[0]
    return file_id or hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def run_benchmark(
    samples: int = 32,
    grid: int = 32,
    seed: int = 42,
    zip_url: str | None = None,
    zip_path: str | None = None,
) -> dict:
    uri = os.environ.get("MILVUS_URI", DEFAULT_URI)
    token = os.environ.get("MILVUS_TOKEN") or None
    user = os.environ.get("MILVUS_USER") or None
    password = os.environ.get("MILVUS_PASSWORD") or None
    url = zip_url or os.environ.get("GZMH_ZIP_URL", DEFAULT_DATASET_URL)
    local_zip = zip_path or os.environ.get("GZMH_ZIP_PATH") or None
    collection = os.environ.get("BENCH_COLLECTION", COLLECTION)
    dim = grid * grid * 3

    tmp_root = tempfile.mkdtemp(prefix="gzhm-gland-")
    try:
        with open_dataset_archive(url, local_zip) as archive:
            all_images = list_image_entries(archive)
            selected = sample_entries(all_images, samples, seed)
            print(
                f"[dataset] GZMH-GLAND V3 archive={local_zip or url} "
                f"images={len(all_images)} selected={len(selected)}"
            )

            items: list[tuple[int, str, bytes, str]] = []
            originals: dict[int, bytes] = {}
            for idx, name in enumerate(selected, start=1):
                data = _read_entry(archive, name)
                with Image.open(io.BytesIO(data)) as img:
                    size = img.size
                    fmt = img.format
                    img.verify()
                parts = name.split("/")
                split = parts[1] if len(parts) > 2 else "unknown"
                items.append((idx, split, data, Path(name).name))
                originals[idx] = data
                if idx <= 3:
                    print(
                        f"[sample] image_id={idx} entry={name} split={split} "
                        f"format={fmt} size={size} bytes={len(data)}"
                    )

        search = ImageSearch(
            uri=uri,
            collection_name=collection,
            storage=LocalFileStore(os.path.join(tmp_root, "objects")),
            grid=grid,
            token=token,
            user=user,
            password=password,
        ).ensure_collection(recreate=True)
        try:
            t0 = time.perf_counter()
            search.ingest(items)
            ingest_seconds = time.perf_counter() - t0
            stored = search.count()
            if stored != len(items):
                raise RuntimeError(f"expected {len(items)} rows, got {stored}")

            latencies_ms: list[float] = []
            recall_1 = 0
            recall_3 = 0
            fetch_ok = 0
            for idx in range(1, len(items) + 1):
                query = make_query_variant(originals[idx])
                q0 = time.perf_counter()
                hits = search.search_image(query, top_k=3)
                latencies_ms.append((time.perf_counter() - q0) * 1000.0)
                ids = [hit["image_id"] for hit in hits]
                if ids and ids[0] == idx:
                    recall_1 += 1
                if idx in ids[:3]:
                    recall_3 += 1
                if hits and hits[0]["image_id"] == idx:
                    fetched = search.fetch(hits[0]["uri"])
                    if (
                        hashlib.sha256(fetched).hexdigest() == hits[0]["sha256"]
                        and fetched == originals[idx]
                    ):
                        fetch_ok += 1
                if idx <= 3:
                    top = hits[0]
                    print(
                        f"[query] image_id={idx} top1={top['image_id']} "
                        f"score={top['score']:.6f} top1_hit={ids[0] == idx}"
                    )

            n = len(items)
            sizes = [len(v) for v in originals.values()]
            summary = {
                "dataset": "GZMH-GLAND V3",
                "doi": "10.57760/sciencedb.37165",
                "license": "CC BY 4.0",
                "dataset_url_id": dataset_id_from_url(url),
                "collection": collection,
                "samples": n,
                "train_samples": sum(1 for item in items if item[1] == "train"),
                "test_samples": sum(1 for item in items if item[1] == "test"),
                "image_size": "1024x1024",
                "format": "PNG",
                "avg_image_bytes": round(statistics.mean(sizes), 1),
                "embedding": f"{grid}x{grid}x3 RGB grid, COSINE",
                "dim": dim,
                "index": "HNSW(M=16, efConstruction=200)",
                "milvus_rows": stored,
                "ingest_seconds": round(ingest_seconds, 3),
                "query_variant": "JPEG quality=85, same 1024x1024 resolution",
                "recall_at_1": round(recall_1 / n, 4),
                "recall_at_3": round(recall_3 / n, 4),
                "fetch_sha256_ok": fetch_ok,
                "latency_ms": {
                    "avg": round(statistics.mean(latencies_ms), 3),
                    "p50": round(_percentile(latencies_ms, 0.50), 3),
                    "p95": round(_percentile(latencies_ms, 0.95), 3),
                },
            }
            print("BENCH_SUMMARY " + json.dumps(summary, ensure_ascii=False))
            return summary
        finally:
            search.drop()
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def _parse_positive_int(value: str, name: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise SystemExit(f"{name} must be an integer, got {value!r}") from exc
    if parsed <= 0:
        raise SystemExit(f"{name} must be positive, got {parsed}")
    return parsed


def main() -> None:
    samples = _parse_positive_int(os.environ.get("BENCH_SAMPLES", "32"), "BENCH_SAMPLES")
    grid = _parse_positive_int(os.environ.get("BENCH_GRID", "32"), "BENCH_GRID")
    seed = _parse_positive_int(os.environ.get("BENCH_SEED", "42"), "BENCH_SEED")
    run_benchmark(samples=samples, grid=grid, seed=seed)


if __name__ == "__main__":
    main()