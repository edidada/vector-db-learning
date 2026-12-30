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
| 测试框架 | `pytest>=8.0`（实测解析到 pytest 9.2.0，Python 3.12.16）；`pillow>=10.0` 用于图片向量检索测试 |
| 鉴权 | 开启：`COMMON_SECURITY_AUTHORIZATIONENABLED=true`；CI 新实例默认超级用户 `root` / 初始密码 `Milvus`，workflow 通过 `MILVUS_TOKEN=root:Milvus` 使用 |
| Action 版本 | `actions/checkout@v7`、`actions/setup-python@v6`、`actions/upload-artifact@v7` |

> 硬件说明：Milvus standalone 单容器在 4C/16G runner 上运行毫无压力（本次测试数据只有 4 条 8 维向量 + 4 条 192 维图片向量）；
> 镜像压缩下载约 537 MB（amd64），runner 的磁盘空间充足。

## 2. 安装步骤

完整流程在 `.github/workflows/milvus-ci.yml`，核心步骤：

1. **Checkout**：`actions/checkout@v7` 拉取本仓库代码。
2. **安装 Python 依赖**：`python -m pip install -e ".[dev]"`，安装本仓库包与 `pymilvus`、`pytest`。
3. **部署 Milvus standalone 安装包**：`bash scripts/deploy_milvus_standalone.sh`
   - 下载 Milvus 官方 v3.0.8 tag 的 `scripts/standalone_embed.sh` 安装脚本到 `${RUNNER_TEMP}/milvus-standalone`；
   - 把脚本内的 `MILVUS_IMAGE` 强制改为 `milvusdb/milvus:v3.0.8`（官方 tag v3.0.8 的脚本里写的还是 `v3.0.7`）；
   - **与 WSL 二进制部署保持一致**：向 `standalone_embed.sh` 的 `docker run` 参数注入 `-e COMMON_SECURITY_AUTHORIZATIONENABLED=true`，开启鉴权（新实例默认 `root` / `Milvus`）；
   - 执行 `bash standalone_embed.sh start`：脚本先 `docker run` 准备数据目录权限，再启动 `milvus-standalone` 容器，
     暴露 gRPC `19530`、HTTP 健康检查 `9091`、etcd `2379`，并等待容器 healthy；
   - 外层用 `timeout 420` 包裹，避免容器起不来时无限等待；失败时打印 `docker ps -a` 与 `docker logs`；
   - 最后轮询 `http://127.0.0.1:9091/healthz` 确认 HTTP 健康检查通过。
4. **等待 gRPC 端口可用**：`python scripts/wait_for_milvus.py`，先 TCP 探测 19530，再用 `MilvusClient(uri, token=MILVUS_TOKEN).list_collections()` 确认可服务。
5. **运行本仓库测试**：`pytest`（共 17 项：`tests/test_milvus_store.py` 11 项——建表、插入、过滤查询、计数、向量检索、过滤检索、upsert、删除、维度校验、客户端维度保护、开启鉴权时无凭据拒绝；`tests/test_image_search.py` 4 项——图片入库与元数据、JPEG 变体检索并取回原图校验 sha256、label 过滤检索、本地文件存储校验；`tests/test_high_res_benchmark.py` 2 项——高像素抽样与 1024 PNG/JPEG 变体、3072 维向量离线测试）。
6. **运行端到端示例**：`python -m vector_db_learning.demo`，走一遍 `insert → query → search → filtered search → upsert → delete`。
7. **运行图片向量检索示例**：`python -m vector_db_learning.image_demo`（本地文件存原图 + Milvus 存 192 维图片向量与 URI，打印 Top-1/Top-2 与取回校验结果；详见 [image-vector-search.md](./image-vector-search.md)）。
8. **收集与上传日志**：无论成功失败都收集 `docker ps -a`、`healthz`、`milvus-standalone` 容器日志，作为 artifact `milvus-standalone-logs` 上传。
9. **清理**：停止并删除 `milvus-standalone` 容器。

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
| 3 | 首次 CI：3 个向量检索用例报 `KeyError: 'id'`（`pymilvus/client/search_result.py` 的 `Hit.__getitem__`） | pymilvus 3.x 的 `Hit` 不再把主键放在 `"id"` 键下，而是直接放在**主键字段名** `"doc_id"` 下（结构为 `{doc_id: 2, distance: 1.0, entity: {...}}`）；2.x 旧格式才是 `"id"` | `store.search()` 改为先读 `hit.get("doc_id")`，取不到再回退 `hit.get("id")`，同时兼容 pymilvus 2.x / 3.x；修复后 10 个用例全部通过 |
| 4 | 本地 Windows 提交时 git 提示 `LF will be replaced by CRLF` | Windows 上 `core.autocrlf` 导致工作区换行符转换警告 | 仓库内文件在 git index 中保持 LF（`git ls-files --eol` 确认 `i/lf`），runner 上 checkout 后脚本正常执行；无需额外处理 |
| 5 | 开启鉴权后，无凭据的 `wait_for_milvus.py` / `pytest` / `demo` 会被拒绝 | 服务端开启 `COMMON_SECURITY_AUTHORIZATIONENABLED=true` 后所有请求需携带 token 或用户名/密码 | workflow 设置 `MILVUS_TOKEN=root:Milvus`；`wait_for_milvus.py`、`tests/conftest.py`、`demo.py` 读取该环境变量并传给 `MilvusClient` / `DocumentStore`；CI 中新增的鉴权用例验证无凭据连接确实被拒绝 |

## 5. 操作结论（实测）

- **CI 运行**：最新 `Milvus Standalone CI`（workflow run `52650725713`，commit `133b8c0`）全部通过；`pytest` 为 `17 passed in 39.33s`；日志确认容器注入 `-e COMMON_SECURITY_AUTHORIZATIONENABLED=true`，同一 job 内依次完成 Milvus 部署、`pytest`、端到端 demo、图片向量检索 demo 和日志上传。
- **高像素 benchmark**：同 commit 另有手动 workflow `High-Res Image Benchmark (GZMH-GLAND)`（run `52651090951`）通过，通过 HTTP Range 抽样 32 张 1024×1024 PNG 入库 Milvus，Recall@1=1.0，耗时 2 分 20 秒，不影响默认 CI；详见 [high-res-image-benchmark.md](./high-res-image-benchmark.md)。
- **Milvus 部署**：下载 `standalone_embed.sh`（v3.0.8 tag）→ 强制 `MILVUS_IMAGE=milvusdb/milvus:v3.0.8` + 注入鉴权环境变量 → 拉取镜像并启动，容器状态 `Up 5 seconds (healthy)`，端口 `2379 / 9091 / 19530` 正常映射；`scripts/wait_for_milvus.py` 第 1 次尝试即用 token 连上 gRPC 19530（`collections=[]`）。
- **测试结果**：`17 passed in 39.33s`，覆盖 schema/索引创建、insert、count(*)、条件查询、前缀 like、向量检索（最近邻 `doc_id=2`，`score=1.0`）、带过滤的向量检索、upsert 覆盖、delete（按主键/按 filter）、客户端与服务端维度校验、**开启鉴权时无凭据连接被拒绝**，4 项图片向量检索用例（原图存 runner 本地临时目录、向量与 URI 存 Milvus、JPEG 变体检索命中原图并取回校验 sha256），以及 2 项高像素 benchmark 离线辅助用例。
- **Demo 输出**：文本 demo：`insert → 4 rows`；`query category == vector-db → doc_id 2,4`；`search unit(1) → doc_id 2 (score 1.0)`；`filtered search → doc_id 2,4`；`upsert doc_id=3 → year 2026, 仍 4 rows`；`delete doc_id=4 → 3 rows`。图片 demo：`images stored in Milvus: 4`；`red_circle` 变体查询 Top-1 `image_id=1, score=0.9972`，Top-2 `orange_bars, score=0.2278`；按 URI 取回原图 `465 bytes`，`sha256_match=True`。
- **可复现性**：`docs`、代码与 workflow 均在同一个仓库；每次 push / PR 自动执行，失败时可通过 artifact `milvus-standalone-logs` 查看 `docker ps -a`、`healthz` 与 Milvus 容器日志。
- **结论**：GitHub Actions 托管 runner 完全可以用官方 standalone 安装脚本拉起开启鉴权的 Milvus v3.0.8 单机版，作为本仓库集成测试的真实后端；即使没有 MinIO/S3，也可用本地文件存储 + 生成的测试图片跑通图片向量检索链路（方案见 [image-vector-search.md](./image-vector-search.md)）。