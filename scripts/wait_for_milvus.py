#!/usr/bin/env python3
"""等待 Milvus gRPC 端口可用且能执行 list_collections()。

用法：
    MILVUS_URI=http://127.0.0.1:19530 python scripts/wait_for_milvus.py
"""

from __future__ import annotations

import os
import socket
import sys
import time
from urllib.parse import urlparse

from pymilvus import MilvusClient

URI = os.environ.get("MILVUS_URI", "http://127.0.0.1:19530")
TOKEN = os.environ.get("MILVUS_TOKEN", "")
TIMEOUT = float(os.environ.get("MILVUS_WAIT_TIMEOUT", "180"))


def tcp_ready(uri: str, timeout: float = 2.0) -> bool:
    """对 http(s):// 或 host:port 形式先做 TCP 探测，避免 pymilvus 在端口未监听时长时间重试。"""
    if "://" not in uri and not uri.endswith(".db"):
        uri = f"http://{uri}"
    parsed = urlparse(uri)
    if parsed.scheme not in ("http", "https", "grpc"):
        # 例如 milvus-lite 的本地文件路径 ./milvus_demo.db，直接交给 pymilvus 判断
        return True
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 19530
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def main() -> int:
    deadline = time.time() + TIMEOUT
    last_error: Exception | None = None
    attempt = 0
    while time.time() < deadline:
        attempt += 1
        if not tcp_ready(URI):
            last_error = RuntimeError(f"TCP {URI} not open yet")
            time.sleep(2)
            continue
        try:
            # 服务端开启鉴权时用 MILVUS_TOKEN=user:password 探测；未开启时传空 token 即可
            client = MilvusClient(uri=URI, token=TOKEN, timeout=5)
            collections = client.list_collections()
            print(f"Milvus is ready at {URI} (attempt {attempt}, collections={collections})")
            return 0
        except Exception as exc:  # noqa: BLE001 - 等待期间任何连接错误都重试
            last_error = exc
            print(f"waiting for Milvus at {URI} (attempt {attempt}): {exc}", flush=True)
            time.sleep(3)
    print(f"Milvus not ready within {TIMEOUT:.0f}s: {last_error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())