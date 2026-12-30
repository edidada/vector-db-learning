# Qdrant 集成测试（GitHub Actions）

本文档记录本仓库接入 Qdrant 的方式、测试覆盖、问题处理与实测结果。面向有 RDBMS 背景的读者，重点说明 Qdrant 与 SQL / Milvus 的映射关系。

> **验证方式：只使用 GitHub Actions 测试**。工作流 `.github/workflows/qdrant-ci.yml` 在每次 push / PR 到 `main` 时自动运行，也可用 `workflow_dispatch` 手动触发。不在 WSL 或本地运行 pytest 作为验收路径。

## 1. 版本与环境

| 组件 | 版本 / 配置 |
| --- | --- |
| Qdrant Server | `qdrant/qdrant:v1.21.0`（Docker 镜像） |
| Python 客户端 | `qdrant-client==1.21.0`（optional extra `qdrant`） |
| Python | 3.12（`qdrant-client 1.21` 要求 Python >= 3.11） |
| CI Runner | `ubuntu-latest`（本次实测 Ubuntu 26.04） |
| 端口 | HTTP `6333`、gRPC `6334` |
| 鉴权 | 服务端设置 `QDRANT__SERVICE__API_KEY`，客户端通过 `api_key` 传入 |
| 距离 / 索引 | COSINE、HNSW（`m=16, ef_construct=200`） |
| Payload 索引 | `category` KEYWORD、`published_year` INTEGER |

新增/修改的文件：

| 路径 | 说明 |
| --- | --- |
| `src/vector_db_learning/qdrant_store.py` | `QdrantDocumentStore`：与 Milvus `DocumentStore` 对等的建表、insert、upsert、delete、query、count、search |
| `src/vector_db_learning/qdrant_demo.py` | Qdrant 端到端演示：`python -m vector_db_learning.qdrant_demo` |
| `tests/test_qdrant_store.py` | 针对真实 Qdrant 服务的 11 项集成测试 |
| `.github/workflows/qdrant-ci.yml` | 部署 Qdrant → pytest → demo → 收集日志 artifact |
| `pyproject.toml` | 新增 optional extra：`qdrant = ["qdrant-client==1.21.0"]` |
| `tests/conftest.py` | 未设置 `QDRANT_URL` 时忽略 `test_qdrant_store.py`，避免默认 Milvus CI 误收集 |

## 2. GitHub Actions 部署步骤

`.github/workflows/qdrant-ci.yml` 的关键步骤：

1. **安装依赖**：`python -m pip install -e ".[dev,qdrant]"`，用 `importlib.metadata.version("qdrant-client")` 打印客户端版本。
2. **启动 Qdrant 容器**：

   ```bash
   sudo docker run -d --name qdrant-test \
     -p 6333:6333 -p 6334:6334 \
     -e QDRANT__SERVICE__API_KEY="$QDRANT_API_KEY" \
     qdrant/qdrant:v1.21.0
   ```

3. **等待就绪并验证鉴权**：循环请求 `GET http://127.0.0.1:6333/collections`（带 `api-key` 请求头）直到返回 HTTP 200；同时打印不带凭据时的状态码，确认被拒绝。
4. **运行测试**：`pytest tests/test_qdrant_store.py -v`（此时环境变量 `QDRANT_URL=http://127.0.0.1:6333`、`QDRANT_API_KEY=qdrant-ci-test-key`）。
5. **运行端到端 demo**：`python -m vector_db_learning.qdrant_demo`。
6. **收集日志**：`docker ps -a`、`docker logs qdrant-test` 上传为 artifact `qdrant-ci-logs`，最后清理容器。

## 3. 测试覆盖（11 项）

| 测试 | 对应概念 / SQL 类比 |
| --- | --- |
| `test_collection_schema_and_payload_index` | `DESCRIBE TABLE`：维度 8、距离 COSINE、payload 索引 `category` / `published_year` |
| `test_insert_and_count` | `INSERT` + `SELECT COUNT(*) [WHERE ...]` |
| `test_query_with_filter_and_primary_key` | 组合条件过滤（`must` + `MatchValue` + `Range gte`）与按主键 retrieve |
| `test_query_range_filter` | 范围过滤与 `output_fields` 投影 |
| `test_vector_search_returns_nearest_neighbor` | 向量 Top-K 检索与 score |
| `test_filtered_search_only_returns_matching_rows` | 带过滤条件的向量检索（先过滤再排序） |
| `test_upsert_is_insert_on_conflict` | 同 id 覆盖整行，行数不变且新向量立即可查 |
| `test_delete_by_ids_and_filter` | 按 id 列表 / Filter 删除 |
| `test_client_side_dimension_guard` | 客户端维度校验 |
| `test_server_rejects_wrong_dimension` | 服务端拒绝错误维度 |
| `test_requires_api_key_when_auth_enabled` | 开启 API key 后，无凭据客户端被拒绝 |

## 4. RDBMS / Milvus / Qdrant 概念对照

| RDBMS | Milvus | Qdrant |
| --- | --- | --- |
| `CREATE TABLE` | collection + schema（字段类型固定） | collection + `VectorParams`；payload 无固定 schema，可动态添加字段 |
| row | entity | point（`id` + `vector` + `payload`） |
| 二级索引 | `INVERTED` 标量索引 | `create_payload_index`（KEYWORD / INTEGER 等） |
| `WHERE category = 'x' AND year >= 2025` | filter expression 字符串 | `models.Filter(must=[FieldCondition(...), FieldCondition(key=..., range=Range(gte=...))])` |
| `LIKE 'prefix%'` | 前缀匹配表达式 | 可用文本索引 / 其他条件；本示例未覆盖全文匹配 |
| `INSERT ... ON CONFLICT DO UPDATE` | `upsert` | `upsert`（Qdrant 主写入语义本身就是按 id 覆盖） |
| `DELETE WHERE id IN (...)` / 条件删除 | `delete(ids=...)` / `delete(filter=...)` | `delete(points_selector=PointIdsList(...) / FilterSelector(...))` |
| `ORDER BY embedding <=> :q LIMIT k` | `search` | `query_points`（或 `search`） |
| 鉴权 | `token=user:password` | 请求头 `api-key` / 客户端 `api_key` |
| 事务 | 无跨行多语句事务 | 无跨点事务；批量写入以操作/等待语义保证可见性 |

## 5. 问题与处理

1. **`qdrant_client` 没有 `__version__` 属性**
   - 现象：CI 首次运行在版本打印步骤报 `AttributeError: module 'qdrant_client' has no attribute '__version__'`。
   - 处理：改用 `importlib.metadata.version("qdrant-client")`。
2. **API key + HTTP 的 `UserWarning`**
   - 现象：测试输出 10 条 `UserWarning: Api key is used with an insecure connection.`，不影响结果。
   - 说明：本地/CI 用 `http://127.0.0.1:6333` 且开启 API key 时客户端会告警；生产环境应使用 HTTPS。
3. **Python 版本约束**
   - `qdrant-client==1.21.0` 要求 Python >= 3.11；仓库 CI 使用 3.12，因此将 Qdrant 放在 optional extra `qdrant` 中，Milvus 默认安装不受影响。
4. **默认 Milvus CI 误收集 Qdrant 测试**
   - 处理：`tests/conftest.py` 在未设置 `QDRANT_URL` 时把 `test_qdrant_store.py` 加入 `collect_ignore`；Qdrant CI 设置 `QDRANT_URL` 后正常收集。
5. **Qdrant collection 维度校验**
   - 服务端在 upsert 错误维度向量时返回错误（包含 `expected dim`），由 `test_server_rejects_wrong_dimension` 覆盖。

## 6. 实测结果（GitHub Actions）

| 项目 | 结果 |
| --- | --- |
| Qdrant CI run | `52660595622`（commit `ebac1d7`，success） |
| 部署 + 测试总耗时 | 约 38 秒 |
| pytest | `11 passed, 10 warnings in 1.45s` |
| demo 输出 | `points=4` → 过滤 `[2, 4]` → `unit(1)` Top-2 `(2, 1.0, 'Milvus HNSW Index')`, `(4, 0.0, 'Milvus Hybrid Search')` → upsert 后 `doc_id=3` 更新且 `points=4` → 删除 id=4 与 `category=kv` 后 `points=2` |
| artifact | `qdrant-ci-logs`（`docker-ps.txt`、`qdrant.log`） |

手动触发（Windows PowerShell，使用 `edidada` 账号）：

```powershell
gh workflow run qdrant-ci.yml --repo edidada/vector-db-learning
gh run watch --repo edidada/vector-db-learning --exit-status
```