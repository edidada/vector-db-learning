#!/usr/bin/env bash
# 在 GitHub Actions runner（ubuntu-latest，预装 Docker）上部署 Milvus 单机版（standalone）。
#
# 做法：下载 Milvus 官方 v3.0.8 的 standalone_embed.sh 安装脚本（内嵌 etcd、本地存储，
# 单容器同时提供 gRPC 19530 / HTTP 健康检查 9091），把镜像版本固定为 v3.0.8 后启动，
# 最后轮询 9091/healthz 确认就绪。
#
# 可通过环境变量覆盖：
#   MILVUS_VERSION        默认 3.0.8
#   MILVUS_IMAGE          默认 milvusdb/milvus:v${MILVUS_VERSION}
#   MILVUS_INSTALL_DIR    默认 ${RUNNER_TEMP:-/tmp}/milvus-standalone
#   MILVUS_HEALTH_URL     默认 http://127.0.0.1:9091/healthz
#   MILVUS_START_TIMEOUT  默认 420（秒）

set -euo pipefail

MILVUS_VERSION="${MILVUS_VERSION:-3.0.8}"
MILVUS_IMAGE="${MILVUS_IMAGE:-milvusdb/milvus:v${MILVUS_VERSION}}"
INSTALL_DIR="${MILVUS_INSTALL_DIR:-${RUNNER_TEMP:-/tmp}/milvus-standalone}"
HEALTH_URL="${MILVUS_HEALTH_URL:-http://127.0.0.1:9091/healthz}"
START_TIMEOUT="${MILVUS_START_TIMEOUT:-420}"

# runner 上当前用户可直接调用 docker；本地需要 sudo 时自动加前缀
if docker info >/dev/null 2>&1; then
  SUDO=""
else
  SUDO="sudo"
fi
export SUDO

dump_diagnostics() {
  echo "===== Milvus 启动失败，诊断信息 =====" >&2
  ${SUDO} docker ps -a --filter name=milvus-standalone >&2 || true
  ${SUDO} docker logs --tail 200 milvus-standalone >&2 || true
}

echo "[1/4] 准备目录 ${INSTALL_DIR}，下载 Milvus v${MILVUS_VERSION} 官方 standalone_embed.sh"
mkdir -p "${INSTALL_DIR}"
cd "${INSTALL_DIR}"
curl -fsSL --retry 3 --retry-delay 5 \
  "https://raw.githubusercontent.com/milvus-io/milvus/v${MILVUS_VERSION}/scripts/standalone_embed.sh" \
  -o standalone_embed.sh

# 官方脚本里的镜像 tag 可能落后于 release tag（v3.0.8 脚本里写的是 v3.0.7），统一强制成指定镜像
sed -i "s|^MILVUS_IMAGE=.*|MILVUS_IMAGE=${MILVUS_IMAGE}|" standalone_embed.sh
grep -n "^MILVUS_IMAGE=" standalone_embed.sh

# 与 WSL 二进制部署保持一致：开启鉴权（默认超级用户 root / 初始密码 Milvus，CI 里由 MILVUS_TOKEN 使用）
if ! grep -q "COMMON_SECURITY_AUTHORIZATIONENABLED" standalone_embed.sh; then
  python3 - <<'PY'
from pathlib import Path
p = Path("standalone_embed.sh")
s = p.read_text()
needle = "        -e DEPLOY_MODE=STANDALONE \\\n"
if "COMMON_SECURITY_AUTHORIZATIONENABLED" not in s:
    s = s.replace(needle, needle + "        -e COMMON_SECURITY_AUTHORIZATIONENABLED=true \\\n")
p.write_text(s)
PY
fi
grep -n "COMMON_SECURITY_AUTHORIZATIONENABLED" standalone_embed.sh

# standalone_embed.sh 内部使用 sudo docker，runner 上或安装了 sudo 的环境可直接运行
echo "[2/4] 启动 Milvus standalone（镜像 ${MILVUS_IMAGE}）"
if ! timeout --kill-after=15 "${START_TIMEOUT}" bash standalone_embed.sh start; then
  echo "standalone_embed.sh start 失败或超过 ${START_TIMEOUT}s 未就绪" >&2
  dump_diagnostics
  exit 1
fi

echo "[3/4] 等待 HTTP 健康检查 ${HEALTH_URL}"
deadline=$((SECONDS + 120))
until curl -fsS "${HEALTH_URL}" >/dev/null 2>&1; do
  if (( SECONDS >= deadline )); then
    echo "健康检查超时：${HEALTH_URL}" >&2
    dump_diagnostics
    exit 1
  fi
  sleep 3
done

echo "[4/4] Milvus 已就绪"
curl -fsS "${HEALTH_URL}"; echo
${SUDO} docker ps --filter name=milvus-standalone \
  --format "table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}"