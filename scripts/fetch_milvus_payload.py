#!/usr/bin/env python3
"""从官方 milvusdb/milvus 镜像中提取 Milvus standalone 二进制部署所需载荷。

背景：Milvus 3.0.x 官方 Release 仅发布 Docker Compose 配置，不提供 RPM/DEB/二进制 tarball。
因此 WSL 二进制部署从官方 amd64 镜像（v3.0.8 digest=sha256:83995ce2a06b2c94b399b364dec053d3d2cd59733945f2a7cb91a0cf5a6ca6ec）
中提取 /milvus/bin/milvus、/milvus/configs、/milvus/lib（镜像第 4~8 层），并逐层校验 sha256。

默认使用 DaoCloud 镜像站（WSL 内直连 registry-1.docker.io 超时）；也可用 --mirror/--token-url 改成官方源。
需以 root 运行（写入 /opt、chown milvus）。示例：
    wsl -u root python3 scripts/fetch_milvus_payload.py --tag v3.0.8 --target /opt/milvus
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

DEFAULT_MIRROR = "https://docker.m.daocloud.io"
DEFAULT_TOKEN_URL = (
    "https://m.daocloud.io/auth/token?service=docker.m.daocloud.io"
    "&scope=repository:milvusdb/milvus:pull"
)
REPO = "milvusdb/milvus"
ACCEPT = ",".join([
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
])
# azurefile 插件层（layer 8）仅 32 字节，无实际文件，忽略；v3.0.8 的 4=bin 5=configs 6=lib 7=fipsmodule.cnf
PAYLOAD_LAYER_INDEXES = [4, 5, 6, 7]


def curl(url: str, token: str | None = None, accept: str | None = None,
         out: str | None = None, timeout: int = 1800, retries: int = 5) -> bytes | None:
    cmd = ["curl", "-4", "-fsSL", "--retry", str(retries), "--retry-delay", "3",
           "--retry-all-errors", "-m", str(timeout)]
    if out and os.path.exists(out):
        cmd += ["-C", "-"]
    if token:
        cmd += ["-H", f"Authorization: Bearer {token}"]
    if accept:
        cmd += ["-H", f"Accept: {accept}"]
    if out:
        cmd += ["-o", out]
    cmd.append(url)
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        sys.stderr.write(res.stderr.decode(errors="replace")[-2000:])
        raise RuntimeError(f"curl failed ({res.returncode}) for {url}")
    return None if out else res.stdout


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="v3.0.8", help="Milvus 镜像 tag")
    ap.add_argument("--target", default="/opt/milvus", help="提取后的 Milvus 根目录")
    ap.add_argument("--cache-dir", default="/var/cache/milvus-dist/layers")
    ap.add_argument("--mirror", default=DEFAULT_MIRROR)
    ap.add_argument("--token-url", default=DEFAULT_TOKEN_URL)
    ap.add_argument("--keep-layers", action="store_true", help="保留已下载的层缓存")
    args = ap.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs("/opt", exist_ok=True)
    tok = json.loads(curl(args.token_url))["token"]
    idx = json.loads(curl(f"{args.mirror}/v2/{REPO}/manifests/{args.tag}", tok, ACCEPT))
    amd64 = [m for m in idx["manifests"] if m["platform"].get("architecture") == "amd64"
             and m["platform"].get("os") == "linux"][0]
    print(f"[manifest] {REPO}:{args.tag} amd64 digest = {amd64['digest']}", flush=True)
    man = json.loads(curl(f"{args.mirror}/v2/{REPO}/manifests/{amd64['digest']}", tok, ACCEPT))
    layers = man["layers"]
    print(f"[manifest] {len(layers)} layers", flush=True)
    for i, l in enumerate(layers):
        print(f"  layer[{i}] {l['digest'][:19]}... {l['size'] / 1048576:.1f} MiB", flush=True)

    for i in PAYLOAD_LAYER_INDEXES:
        layer = layers[i]
        digest = layer["digest"]
        hex_digest = digest.split(":", 1)[1]
        path = os.path.join(args.cache_dir, f"{hex_digest}.tar.gz")
        if os.path.exists(path) and sha256_file(path) == hex_digest:
            print(f"[layer {i}] cache hit {path}", flush=True)
        else:
            print(f"[layer {i}] downloading {digest} ({layer['size'] / 1048576:.1f} MiB)...", flush=True)
            t0 = time.time()
            curl(f"{args.mirror}/v2/{REPO}/blobs/{digest}", tok, None, path,
                 timeout=3600, retries=8)
            size_mb = os.path.getsize(path) / 1048576
            actual = sha256_file(path)
            if actual != hex_digest:
                raise SystemExit(f"digest mismatch for {digest}: got {actual}")
            print(f"[layer {i}] downloaded {size_mb:.1f} MiB in {time.time() - t0:.1f}s, sha256 OK",
                  flush=True)
        print(f"[layer {i}] extracting to / ...", flush=True)
        subprocess.run(["tar", "--no-same-owner", "-xzf", path, "-C", "/opt"], check=True)

    # 修复镜像 tar 里偏紧的权限（部分目录 500/600），保证 milvus 用户可读可执行
    subprocess.run(["chown", "-R", "milvus:milvus", args.target], check=True)
    subprocess.run(["chmod", "-R", "u+rwX,go+rX", args.target], check=True)
    subprocess.run(["chmod", "755", os.path.join(args.target, "bin", "milvus")], check=True)
    if not args.keep_layers:
        subprocess.run(["rm", "-rf", args.cache_dir], check=True)
    print("[done] extracted to", args.target, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())