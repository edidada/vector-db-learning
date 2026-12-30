# 图片向量检索：方案选择与 GitHub Actions 测试

本文记录本仓库在**没有 MinIO/S3 的 GitHub Actions runner** 上，如何实际测试“图片的向量检索”。
结论先说：采用 **本地目录对象存储 `LocalFileStore` + Pillow 确定性图像特征（8×8 RGB 网格，192 维）+ Milvus HNSW/COSINE**，
原图文件与向量分离存储，CI 中用生成的 4 张测试图跑通“入库 → 检索 → 按 URI 取回原图 → sha256 校验”。

## 1. 为什么选这个方案

CI 环境约束：GitHub Actions `ubuntu-latest` 没有预置 MinIO/S3/OSS；同时默认 CI 不适合下载几百 MB 的 CLIP 模型权重。

| 候选方案 | 结论 | 原因 |
| --- | --- | --- |
| A. `LocalFileStore`（runner 临时目录）+ 轻量确定性图像特征 | **采用** | 不依赖外部对象存储和模型下载，离线可重复；完整覆盖“原图存文件、向量与 URI 存 Milvus、检索后按 URI 取回原图”的链路 |
| B. CI 中 `docker run minio/minio` + S3 适配器 | 暂不采用 | 增加一个容器与 bucket/凭据初始化步骤，对验证 Milvus 图片检索链路不是必需；生产可将 `LocalFileStore` 换成 S3/OSS 适配器（`put/get` 接口不变） |
| C. 默认 CI 跑真实 CLIP/SigLIP 模型 | 暂不采用 | 依赖 PyTorch 和数百 MB 权重，拉取慢、易受网络影响；真实模型接入位置已预留为可替换的 embedding 函数 |

> 说明：本方案的特征提取器是**图像像素特征**（缩略 RGB 网格），不是语义模型；它验证的是图片检索的工程链路与 Milvus 向量检索能力。
> 需要“以文搜图/语义搜图”时，把 `image_to_embedding()` 换成 CLIP 等模型输出即可，但 collection 的向量维度必须与模型输出一致（需新建 collection 或重建）。

## 2. 数据与表结构（RDBMS 背景对照）

| Milvus 字段 | 类型 | 说明 | RDBMS 对照 |
| --- | --- | --- | --- |
| `image_id` | INT64（主键） | 图片 ID | `PRIMARY KEY` |
| `label` | VARCHAR(64) | 图片类别/标签，用于标量过滤 | `VARCHAR` + 普通索引 |
| `filename` | VARCHAR(128) | 原始文件名 | `VARCHAR` |
| `sha256` | VARCHAR(64) | 原图内容哈希，用于校验取回文件是否一致 | `CHAR(64)` |
| `uri` | VARCHAR(1024) | 原图在对象存储中的位置（CI 中为 `file://...`） | 存文件路径/URL 的列 |
| `embedding` | FLOAT_VECTOR(192) | 图像特征向量 | 没有直接对应；类比“带 ANN 索引的向量列” |

关键点（和前面讨论一致）：**Milvus 不保存图片二进制本身**，只保存向量、元数据和 URI；原图放在对象存储/本地文件系统。

collection 设计：
- collection 名：`image_assets`（测试每次用 `test_images_<随机后缀>`，结束后 drop，不污染持久化数据）
- 向量索引：`embedding` 上 HNSW，`metric_type=COSINE`，`M=16`，`efConstruction=200`
- 标量索引：`label` 上 `INVERTED`
- 维度：`8 × 8 × 3 = 192`，与已有 `kb_docs`（8 维演示向量）分开，互不影响

## 3. 代码与调用链

| 路径 | 说明 |
| --- | --- |
| `src/vector_db_learning/image_search.py` | `LocalFileStore`（本地文件存储）、`image_to_embedding()`（Pillow 8×8 RGB 特征）、`ImageSearch`（建表/入库/检索/取回/计数/删除） |
| `src/vector_db_learning/image_demo.py` | 端到端演示：`python -m vector_db_learning.image_demo` |
| `tests/test_image_search.py` | 4 个集成/单元测试 |
| `.github/workflows/milvus-ci.yml` | 在 Milvus 就绪后运行 `pytest` 和 `image_demo` |

调用链：

```text
入库：图片 bytes -> LocalFileStore.put(key, bytes) -> file:// URI
               -> image_to_embedding(bytes) -> 192 维向量
               -> Milvus insert(image_id, label, filename, sha256, uri, embedding)

检索：查询图片 bytes -> image_to_embedding -> Milvus search Top-K（HNSW/COSINE，可带 label 过滤）
                    -> 命中行包含 uri/sha256
                    -> LocalFileStore.get(uri) 取回原图 bytes
                    -> sha256(原图) == 入库记录的 sha256
```

`LocalFileStore.put()` 只取 `key` 的文件名部分（`Path(key).name`），避免路径穿越；`get()` 只接受 `file://` scheme。

## 4. GitHub Actions 上怎么测

`.github/workflows/milvus-ci.yml` 不需要 MinIO/S3：
1. `pytest` 中的 `tests/test_image_search.py` 用 `tmp_path` 创建 `LocalFileStore(tmp_path / "objects")`；
2. Milvus 使用 job 内刚部署的 standalone 实例（`MILVUS_URI=http://127.0.0.1:19530`，`MILVUS_TOKEN=root:Milvus`）；
3. 测试生成 4 张不同主色/构图的 96×96 PNG（红底白圆、蓝底黄方、绿底斜条纹、黑底橙横条），入库后对红色圆图做 **放大到 128×128 + 轻微提亮 + JPEG quality=80** 的变体查询；
4. 断言 Top-1 命中 `red_circle` 原图（`image_id=1`）、得分 > 0.95 且高于 Top-2；再按命中行的 `uri` 取回原图，确认取回字节与入库字节一致且 `sha256` 一致；
5. `python -m vector_db_learning.image_demo` 再跑一遍可视化输出，便于在 Actions 日志中直接看到 Top-1/Top-2 与取回校验结果；
6. 测试结束后 drop 测试 collection，临时目录由 pytest 清理。

测试清单（`tests/test_image_search.py`，共 4 项）：

| 用例 | 验证点 |
| --- | --- |
| `test_image_ingest_embedding_and_metadata` | 入库 4 条；向量 192 维、值域正常、确定一致；Milvus 中只存 URI 与元数据，按 URI 能取回原图 |
| `test_image_search_matches_variant_and_fetches_original` | 变体查询 Top-1 为对应原图、score > 0.95 且高于 Top-2；取回字节与 sha256 一致 |
| `test_filtered_image_search_only_returns_matching_label` | 带 `label == "blue_square"` 过滤只返回该标签；不过滤时 Top-1 也正确 |
| `test_local_file_store_roundtrip_and_scheme_guard` | 本地文件存取一致、路径穿越 key 归一化、非 `file://` scheme 被拒绝 |

## 5. 本地（WSL Milvus 鉴权实例）验证结果

环境：Ubuntu 24.04.1 WSL2，Milvus v3.0.8（systemd `milvus-standalone.service`），已开启鉴权；`/home/milvus/.venv` 安装 `pillow>=10.0` 后运行：

```bash
MILVUS_URI=http://127.0.0.1:19530 MILVUS_TOKEN=root:<密码> \
PYTHONPATH=src pytest -q -p no:cacheprovider
```

- 测试结果：`15 passed in 40.57s`（当时为原有 11 项 + 图片检索 4 项；后续加入高像素辅助测试 2 项，当前完整套件为 17 项）。
- `python -m vector_db_learning.image_demo` 输出：
  - `[ingest] images stored in Milvus: 4`
  - `[search] red_circle` 的 JPEG 变体 → Top-1 `image_id=1, label=red_circle, score=0.9972`；Top-2 `image_id=4, label=orange_bars, score=0.2278`
  - `[fetch ] ... bytes=465 sha256_match=True`

GitHub Actions 实测（commit `d9b209c`，run `52549107399`）：
- job `Deploy Milvus v3.0.8 standalone and test repo code` **成功**，总耗时 **1 分 35 秒**；
- `Run pytest against Milvus`：`15 passed in 39.20s`（4 个图片检索用例全部 PASSED）；
- `Run image vector retrieval demo`：入库 4 条，`red_circle` 变体 Top-1 `score=0.9972`、Top-2 `orange_bars score=0.2278`，`fetch` 取回 `465 bytes` 且 `sha256_match=True`；
- runner 上没有启动 MinIO/S3，`file:///tmp/milvus-images-*/objects/...` 即本次 CI 的对象存储位置。

## 6. 问题清单与边界

| # | 问题/边界 | 处理方式 |
| --- | --- | --- |
| 1 | GitHub Actions 没有现成 MinIO/S3 | 默认 CI 用 `LocalFileStore(tmp_path)` 模拟对象存储；`put/get` 接口可无缝替换为 S3/OSS/MinIO 适配器 |
| 2 | 真 CLIP 模型在默认 CI 中太重 | 默认用 Pillow 离线特征保证稳定；真实语义模型作为后续可选任务（手动触发/GPU） |
| 3 | `kb_docs` 是 8 维演示向量，不能直接存 192 维图片向量 | 图片使用独立 collection `image_assets`（192 维）；schema 创建后维度固定，更换 embedding 模型时必须重建 collection |
| 4 | 变体图片字节不同（PNG → JPEG） | 用 `sha256` 校验的是“取回的原图字节与入库原图一致”，不是查询图与原图字节一致；相似度由向量检索负责 |
| 5 | 生产环境 URI 跨主机/权限问题 | 生产应使用带生命周期的对象存储（S3/OSS/MinIO）与可访问 URI，并限制 bucket 访问权限 |
| 6 | 特征区分度的边界 | 8×8 RGB 网格适合验证链路与近似重复图检索；对旋转、裁剪、语义相似（不同图但同主题）效果有限，需要换成 CLIP/SigLIP 等语义 embedding |
| 7 | 需要真实 1024×1024 高像素图片测试 | 见 [high-res-image-benchmark.md](./high-res-image-benchmark.md)：手动触发 `high-res-benchmark.yml`，从 GZMH-GLAND V3 通过 HTTP Range 抽样 1024 PNG，用 32×32 RGB（3072 维）入库 Milvus，不增加默认 PR CI 下载量 |

## 7. 操作结论

- **方案可行且 CI 已验证**：不需要 MinIO/S3，GitHub Actions 上即可用本地文件存储 + 生成的测试图片完成图片向量检索的真实 Milvus 集成测试（run `52549107399`，`15 passed`，图片 demo 通过）。
- **当前默认 CI 测试的是工程链路**：文件解码 → 向量化 → Milvus HNSW/COSINE 检索 → 命中 URI → 取回原图并校验 sha256；同时也覆盖 label 过滤。
- **演进路径清晰**：接入语义搜图时只需替换 `image_to_embedding()` 为 CLIP 等模型并重建对应维度的 collection，存储层可替换为 S3/OSS/MinIO。