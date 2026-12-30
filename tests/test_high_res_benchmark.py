"""高像素 benchmark 的离线辅助测试（不访问 ScienceDB、不依赖 remotezip）。"""

from __future__ import annotations

import io

from PIL import Image

from vector_db_learning.high_res_benchmark import (
    make_query_variant,
    sample_entries,
)
from vector_db_learning.image_search import image_to_embedding


def test_sample_entries_is_deterministic_and_bounded() -> None:
    names = [f"img/train/{i}.png" for i in range(1, 101)]
    a = sample_entries(names, 12, seed=42)
    b = sample_entries(names, 12, seed=42)
    assert a == b
    assert len(a) == 12
    assert len(set(a)) == 12
    assert set(a).issubset(names)
    assert sample_entries(names, 200, seed=42) == names


def test_query_variant_keeps_high_resolution_and_32_grid_embedding() -> None:
    img = Image.new("RGB", (1024, 1024), (120, 80, 160))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    jpg_bytes = make_query_variant(png_bytes, quality=85)
    assert jpg_bytes[:2] == b"\xff\xd8"
    with Image.open(io.BytesIO(jpg_bytes)) as decoded:
        assert decoded.size == (1024, 1024)
        assert decoded.format == "JPEG"

    vec = image_to_embedding(png_bytes, grid=32)
    assert len(vec) == 32 * 32 * 3 == 3072
    assert all(-1.0 <= value <= 1.0 for value in vec)