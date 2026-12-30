# README

向量数据库的学习路线可以概括为：先建立“语义检索”的直觉，再吃透 ANN 索引原理，最后用轻量工具跑通 CRUD 与混合检索。不必一开始就纠结分布式架构，从 Chroma 或 Faiss 入手，半天到一天就能获得实操体感。

### 阶段一：建立核心概念认知（约 2-3 小时）

先搞清楚“为什么需要向量数据库”。传统数据库靠精确匹配或关键词，向量数据库靠“距离”找语义相近的内容。核心链条是：非结构化数据 → Embedding 模型转成向量 → 存入向量库 → 查询时算距离找 Top-K。

需要理解的关键点：
*   距离度量：余弦相似度（文本常用）、欧氏距离（图像/空间数据常用）、点积。
*   向量维度：必须与 Embedding 模型输出严格一致，常见 384 到 3072 维，维度不匹配会直接报错。
*   适用场景：语义搜索、RAG（检索增强生成）、相似推荐。

### 阶段二：理解索引与 ANN 算法（约 3-4 小时）

数据量大时逐条比较（暴力搜索）太慢，必须靠近似最近邻（ANN）索引。重点理解三种主流索引的取舍：

*   Flat（暴力搜索）：结果精确，不用建索引，数据量大时极慢。适合小数据量或过滤后候选很少的场景。
*   IVF（倒排文件）：先分桶，只搜最接近的几个桶。建索引快、内存省，但同等召回率下查询通常比 HNSW 慢。适合数据量大且变化不频繁的场景。
*   HNSW（分层可导航小世界）：基于图的索引，查询快、召回率高，但内存占用大。是目前生产环境最常见的默认选择之一。

如果对原理感兴趣，Datawhale 的 EasyVecDB 教程有从零实现向量数据库的章节，可以加深理解。

### 阶段三：轻量实战（约 2-4 小时）

不要一上来就部署 Milvus 集群。选一个轻量工具跑通 insert → search → update → delete 全流程。

推荐入门组合：
*   Chroma：上手最简单。文本放进去会自动生成 Embedding，自带元数据过滤，适合快速验证想法。
*   Faiss：纯向量索引库，不存原文。需要自己管理 ID 和文本的映射，但性能强、控制粒度细，适合理解底层机制。

最小实操目标：用 Faiss + Sentence-Transformers 写一个 50 行左右的脚本，把几句话转成向量存起来，然后输入一个查询词，打印出最相似的 3 条原文和距离分数。

### 阶段四：进阶与生产化（按需学习）

当需要处理真实业务数据时，再关注以下问题：

*   混合检索：纯向量检索不够用。生产环境通常是“向量检索 + BM25 关键词检索”两路并行，再合并结果。同时要支持元数据过滤（如“只查某公司近一年的文档”），注意过滤条件与向量搜索的结合方式，避免丢结果。
*   选型考量：
    *   pgvector：如果业务数据本来就在 PostgreSQL 里，直接用扩展最省事，还能用 SQL 做事务和联合查询。
    *   Milvus：需要分布式、十亿级规模时的开源选择。
    *   Redis：追求极低延迟、且内存预算充足时考虑。
*   内存估算：1000 万条 1536 维向量，原始数据约 61 GB（按每维 4 字节算），HNSW 图结构还会额外占用内存。提前算好账再选方案。

一句话建议：先花半天用 Chroma 或 Faiss 跑通一个语义搜索 demo，再回头补 ANN 原理和混合检索的坑。动手比只看文档有效得多。

---

### 本仓库实践：Milvus / Qdrant + GitHub Actions

> **验证方式：代码测试只在 GitHub Actions 上执行**（`milvus-ci.yml`、`qdrant-ci.yml` 每次 push/PR 自动运行；高像素 benchmark 用 `high-res-benchmark.yml` 手动触发）。WSL 仅用于 Milvus 部署/运维和 Attu 使用，不要求也不作为 pytest/benchmark 的验收环境。

| 路径 | 说明 |
| --- | --- |
| `src/vector_db_learning/store.py` | `DocumentStore`：基于 `MilvusClient` 的单表 DAO 示例，覆盖建表、insert、query、count、search、upsert、delete，每个方法标注等价 SQL |
| `src/vector_db_learning/demo.py` | 端到端示例：`python -m vector_db_learning.demo` |
| `tests/test_milvus_store.py` | 针对真实 Milvus 实例的集成测试（`pytest`），含开启鉴权时的无凭据拒绝用例 |
| `src/vector_db_learning/image_search.py` | 图片向量检索：`LocalFileStore`（本地文件模拟对象存储）、Pillow 8×8 RGB 特征（192 维）、`ImageSearch` DAO，Milvus 只存向量/元数据/URI |
| `src/vector_db_learning/image_demo.py` | 图片向量检索端到端演示：`python -m vector_db_learning.image_demo` |
| `tests/test_image_search.py` | 图片向量检索集成测试（原图存本地、向量存 Milvus、检索后按 URI 取回原图并校验 sha256） |
| `src/vector_db_learning/high_res_benchmark.py` | 高像素图片 benchmark：GZMH-GLAND 1024×1024 PNG，HTTP Range 抽样子集，32×32 RGB（3072 维）向量 + Milvus HNSW/COSINE |
| `tests/test_high_res_benchmark.py` | 高像素 benchmark 离线辅助测试（不访问 ScienceDB、不依赖 remotezip） |
| `scripts/deploy_milvus_standalone.sh` | 在 GitHub Actions runner 上部署 Milvus v3.0.8 standalone 安装包 |
| `scripts/wait_for_milvus.py` | 等待 Milvus gRPC 19530 就绪 |
| `scripts/fetch_milvus_payload.py` | 从官方 `milvusdb/milvus:v3.0.8` 镜像提取二进制/配置/依赖库载荷（供 WSL 二进制部署，逐层校验 sha256） |
| `.github/workflows/milvus-ci.yml` | CI：部署 Milvus standalone → 运行 pytest → 运行 demo → 上传日志 artifact |
| `src/vector_db_learning/qdrant_store.py` | `QdrantDocumentStore`：基于 Qdrant 的单表 DAO 示例，覆盖建表、insert、upsert、delete、query、count、search，过滤使用 `models.Filter` |
| `src/vector_db_learning/qdrant_demo.py` | Qdrant 端到端示例：`python -m vector_db_learning.qdrant_demo` |
| `tests/test_qdrant_store.py` | 针对真实 Qdrant 服务的 11 项集成测试（含 API key 鉴权拒绝用例） |
| `.github/workflows/qdrant-ci.yml` | Qdrant CI：部署 Qdrant v1.21.0（开启 API key）→ 运行 Qdrant pytest → 运行 qdrant_demo → 上传日志 artifact |
| `docs/vector-db-vs-rdbms.md` | **向量数据库 vs 关系数据库**（给 RDBMS 背景读者的对照文档） |
| `docs/qdrant-github-actions.md` | **Qdrant 集成测试（GitHub Actions）**：部署步骤、RDBMS/Milvus/Qdrant 对照、问题处理与实测结果 |
| `docs/milvus-standalone-github-actions.md` | Milvus standalone 在 GitHub Actions 中的部署步骤、版本、问题与结论 |
| `docs/milvus-wsl-binary-sop.md` | **WSL 二进制部署与运维 SOP**：新建 `milvus` 用户、提取官方镜像载荷、systemd 托管、启停/日志/备份/升级/卸载 |
| `docs/image-vector-search.md` | **图片向量检索方案与 GitHub Actions 测试**：无 MinIO/S3 时用本地文件存储 + 192 维图像特征跑通完整链路 |
| `docs/high-res-image-benchmark.md` | **高像素图片向量化测试（GZMH-GLAND 1024×1024）**：手动触发 workflow、HTTP Range 抽样、3072 维向量检索与实测结果 |

GitHub Actions 负责自动验证（`pytest` + demo + image_demo）；以下命令仅用于非 WSL 环境的临时手工排查，不是必须步骤：

```bash
python -m pip install -e ".[dev]"
MILVUS_TOKEN=root:<密码> MILVUS_URI=http://127.0.0.1:19530 pytest
MILVUS_TOKEN=root:<密码> MILVUS_URI=http://127.0.0.1:19530 python -m vector_db_learning.demo
MILVUS_TOKEN=root:<密码> MILVUS_URI=http://127.0.0.1:19530 python -m vector_db_learning.image_demo
# 可选：高像素 benchmark（需 Milvus，先 pip install -e ".[bench]"；默认从 ScienceDB Range 抽样 32 张）
BENCH_SAMPLES=16 BENCH_GRID=32 MILVUS_TOKEN=root:<密码> MILVUS_URI=http://127.0.0.1:19530 \
  python -m vector_db_learning.high_res_benchmark
# Qdrant（GitHub Actions 的 qdrant-ci.yml 自动验证；手工排查需先启动 Qdrant v1.21.0）
QDRANT_URL=http://127.0.0.1:6333 QDRANT_API_KEY=<key> pytest tests/test_qdrant_store.py -v
QDRANT_URL=http://127.0.0.1:6333 QDRANT_API_KEY=<key> python -m vector_db_learning.qdrant_demo
```
