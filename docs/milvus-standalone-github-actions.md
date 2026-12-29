# Milvus standalone 在 GitHub Actions 中的部署与验证

本文记录本仓库 `.github/workflows/milvus-ci.yml` 如何部署 Milvus（M 开头的开源向量数据库）单机版安装包，
以及用真实实例跑通本仓库代码测试的过程。

## 1. 环境与软件版本

| 项目 | 版本 / 规格 |
| --- | --- |
| CI Runner | GitHub Actions `ubuntu-latest`（x64，官方规格 4 vCPU / 16 GB RAM / 14 GB SSD） |
| 操作系统 | Ubuntu（runner 预装） |
| 容器运行时 | runner 预装 Docker，带 `sudo` 免密 |
| Python | 3.12（`actions/setup-python@v6`） |
| 向量数据库 | Milvus v3.0.8 standalone（镜像 `milvusdb/milvus:v3.0.8`，内嵌 etcd + 本地存储） |
| Python SDK | `pymilvus==3.0.7` |
| 测试框架 | `pytest>=8.0` |
| Action 版本 | `actions/checkout@v7`、`actions/setup-python@v6`、`actions/upload-artifact@v7` |

> 硬件说明：Milvus standalone 单容器在 4C/16G runner 上运行毫无压力（本次测试数据只有 4 条 8 维向量）；
> 镜像压缩下载约 537 MB（amd64），runner 的磁盘空间充足。

## 2. 安装步骤

完整流程在 `.github/workflows/milvus-ci.yml`，核心步骤：

1. **Checkout**：`actions/checkout@v7` 拉取本仓库代码。
2. **安装 Python 依赖**：`python -m pip install -e ".[dev]"`，安装本仓库包与 `pymilvus`、`pytest`。
3. **部署 Milvus standalone 安装包**：`bash scripts/deploy_milvus_standalone.sh`
   - 下载 Milvus 官方 v3.0.8 tag 的 `scripts/standalone_embed.sh` 安装脚本到 `${RUNNER_TEMP}/milvus-standalone`；
   - 把脚本内的 `MILVUS_IMAGE` 强制改为 `milvusdb/milvus:v3.0.8`（官方 tag v3.0.8 的脚本里写的还是 `v3.0.7`）；
   - 执行 `bash standalone_embed.sh start`：脚本先 `docker run` 准备数据目录权限，再启动 `milvus-standalone` 容器，
     暴露 gRPC `19530`、HTTP 健康检查 `9091`、etcd `2379`，并等待容器 healthy；
   - 外层用 `timeout 420` 包裹，避免容器起不来时无限等待；失败时打印 `docker ps -a` 与 `docker logs`；
   - 最后轮询 `http://127.0.0.1:9091/healthz` 确认 HTTP 健康检查通过。
4. **等待 gRPC 端口可用**：`python scripts/wait_for_milvus.py`，先 TCP 探测 19530，再用 `MilvusClient.list_collections()` 确认可服务。
5. **运行本仓库测试**：`pytest`（`tests/test_milvus_store.py`，覆盖建表、插入、过滤查询、计数、向量检索、过滤检索、upsert、删除、维度校验）。
6. **运行端到端示例**：`python -m vector_db_learning.demo`，走一遍 `insert → query → search → filtered search → upsert → delete`。
7. **收集与上传日志**：无论成功失败都收集 `docker ps -a`、`healthz`、`milvus-standalone` 容器日志，作为 artifact `milvus-standalone-logs` 上传。
8. **清理**：停止并删除 `milvus-standalone` 容器。

## 3. 部署脚本关键点

`scripts/deploy_milvus_standalone.sh` 支持以下环境变量覆盖：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `MILVUS_VERSION` | `3.0.8` | 下载对应 tag 的官方安装脚本 |
| `MILVUS_IMAGE` | `milvusdb/milvus:v3.0.8` | 实际运行的镜像 |
| `MILVUS_INSTALL_DIR` | `${RUNNER_TEMP:-/tmp}/milvus-standalone` | 安装目录（不在仓库内，避免污染工作区） |
| `MILVUS_HEALTH_URL` | `http://127.0.0.1:9091/healthz` | HTTP 健康检查地址 |
| `MILVUS_START_TIMEOUT` | `420` | 启动超时（秒） |

## 4. 问题列表与解决方式

| # | 问题 | 原因 | 解决方式 |
| --- | --- | --- | --- |
| 1 | 官方 `standalone_embed.sh`（v3.0.8 tag）内 `MILVUS_IMAGE` 写的是 `v3.0.7` | 官方脚本镜像 tag 未随 release 同步 | 部署脚本用 `sed` 强制改为 `v3.0.8` |
| 2 | `standalone_embed.sh` 的 `wait_for_milvus_running` 是死循环，容器异常时会一直等 | 脚本没有超时退出逻辑 | 外层用 `timeout --kill-after=15 420` 包裹，并补充 HTTP 健康检查与失败诊断日志 |
| 3 | （CI 实测补充） | | |

## 5. 操作结论

（待首次 GitHub Actions 运行完成后补充实测结论）