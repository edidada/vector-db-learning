# 高像素图片向量化测试：GZMH-GLAND（1024×1024）

本文记录在 **不把 2.68 GB 数据集放进默认 PR CI** 的前提下，如何接入真实的高像素（1024×1024 PNG）图片做向量化与 Milvus 检索测试。

## 1. 数据集选择：为什么用 GZMH-GLAND

候选数据集对比（2026-12-30 核对）：

| 数据集 | 像素 / 数量 | 体积与获取方式 | 许可 | 是否适合本仓库 CI |
| --- | --- | --- | --- | --- |
| FFHQ | 1024×1024 PNG，70,000 张 | 仅 `images1024x1024` 就约 89.1 GB，Google Drive 分发 | 研究用途 / 人脸隐私敏感 | 不选：体积过大、依赖网盘、人脸数据不适合公开仓库拉取 |
| StylExNet5k | 1024×1024 PNG，5,000 张（另有 512/384/256/128 降采样版本） | Kaggle 全量约 9.5 GB，下载通常需要 Kaggle 凭据 | CC BY-NC-SA 4.0（非商业） | 不选：体积偏大、需要凭据、非商业许可 |
| **GZMH-GLAND** | **1024×1024 PNG，1,420 张图像 + 1,420 张掩码** | **ScienceDB 单 zip 2.68 GB，公开直链且支持 HTTP Range** | **CC BY 4.0** | **采用：1420 张规模适中、许可宽松、可按 Range 只取抽样子集** |

数据来源：GZMH-GLAND V3（Ganzhou Municipal Hospital Gland dataset），ScienceDB DOI `10.57760/sciencedb.37165`，CSTR `31253.11.sciencedb.37165`。
官方页面：<https://doi.org/10.57760/sciencedb.37165>。
引用格式（ScienceDB 页面）：Libingbing, Liuyongan, Zhengyihong, et al. Ganzhou Municipal Hospital Gland dataset (GZMH_GLAND)[DS/OL]. V3. Science Data Bank, 2026. DOI: 10.57760/sciencedb.37165。

## 2. 数据集结构（实测）

通过 ScienceDB 文件树接口拿到的 V3 直链：

```text
https://download.scidb.cn/download?fileId=e7d29e0e928ce8fbc2cd734cdb9dbff7&path=/V3/GZMH_GLAND.zip&fileName=GZMH_GLAND.zip
```

zip 内 2,846 个条目（不下载整包即可用 `remotezip` 通过 HTTP Range 查看中央目录）：

- `img/train/*.png`：1,136 张 1024×1024 RGB PNG
- `img/test/*.png`：284 张 1024×1024 RGB PNG
- `mask_color/train/*_mask_color.png`、`mask_color/test/*_mask_color.png`：1,420 张同尺寸掩码（本次检索 benchmark 不使用）
- 每张原图约 1.4–2.2 MB（16 张抽样均值约 1.90 MB）

抽样策略：固定随机种子（默认 42）从 1,420 张 `img/` 条目中抽样（默认 32 张），按 zip 条目名读取字节；`split`（`train`/`test`）作为 Milvus 的标量标签字段，可用于过滤查询。

## 3. 向量化与检索设计

| 项目 | 取值 |
| --- | --- |
| 图片尺寸 | 原始 1024×1024 PNG（完整解码，不做预缩放存储） |
| 特征 | Pillow 解码后缩至 **32×32 RGB 网格**，值域归一化到 [-1, 1]，维度 **32×32×3 = 3072** |
| Milvus collection | `image_assets_gzhm_hi_res`（`ImageSearch.ensure_collection(recreate=True)`，运行后 drop） |
| schema | `image_id` INT64 PK、`label` VARCHAR(64)（train/test）、`filename` VARCHAR(128)、`sha256` VARCHAR(64)、`uri` VARCHAR(1024)、`embedding` FLOAT_VECTOR(3072) |
| 索引 | HNSW（`M=16`、`efConstruction=200`、`metric_type=COSINE`）+ `label` INVERTED |
| 存储分离 | 原图 PNG 存 `LocalFileStore` 临时目录（`file://` URI），Milvus 只存向量/元数据/URI |
| 查询变体 | 对每张原图重编码为**同尺寸 1024×1024 JPEG（quality=85）**，模拟高像素有损查询图 |
| 指标 | Recall@1、Recall@3、检索平均延迟/p50/p95、按 URI 取回原图 sha256 校验成功数、入库耗时 |

为什么用 32×32 网格而不是 8×8：高像素图需要更高维特征才能保留更多空间/纹理差异（3072 维 vs 192 维），同时也能验证 Milvus HNSW 在 3072 维、约 2 MB 原图 URI 场景下的建索引与检索；仍是离线、确定性、不下载模型的像素特征，语义搜图需替换为 CLIP/SigLIP 等模型（维度变化需重建 collection）。

代码路径：

| 路径 | 说明 |
| --- | --- |
| `src/vector_db_learning/high_res_benchmark.py` | Range 读取 GZMH-GLAND 子集、1024 JPEG 变体、3072 维检索 benchmark、输出 `BENCH_SUMMARY` JSON |
| `tests/test_high_res_benchmark.py` | 离线辅助测试：抽样确定性、1024×1024 JPEG 变体、3072 维向量（默认 CI 可跑，不访问 ScienceDB） |
| `.github/workflows/high-res-benchmark.yml` | 手动触发（`workflow_dispatch`）的高像素 benchmark workflow |

## 4. GitHub Actions 手动触发方式

默认 PR CI（`milvus-ci.yml`）**不会**下载 GZMH-GLAND；高像素测试独立为手动 workflow：

```bash
gh workflow run high-res-benchmark.yml --repo edidada/vector-db-learning \
  -f samples=32 -f grid=32
```

workflow 步骤：
1. 安装 `.[bench]`（含 `pillow`、`remotezip`）；
2. 用 `scripts/deploy_milvus_standalone.sh` 部署 Milvus v3.0.8 standalone 并开启鉴权，`MILVUS_TOKEN=root:Milvus`；
3. 运行 `python -m vector_db_learning.high_res_benchmark`：
   - `remotezip` 只请求 zip 中央目录与抽样条目字节（不下载 2.68 GB 整包）；
   - 校验每张图是 1024×1024 PNG，写入 `LocalFileStore` 临时目录，生成 3072 维向量写入 Milvus；
   - 每张图做 1024×1024 JPEG(q=85) 变体查询，统计 Recall@1/@3 与延迟，按命中 URI 取回原图并校验 sha256；
4. 终端输出同时写入并上传 artifact `gzhm-gland-high-res-benchmark`（`high-res-benchmark.txt` + Milvus 日志）。

本地 WSL 已有完整 zip 时可用 `GZMH_ZIP_PATH=/path/GZMH_GLAND.zip`，跳过网络 Range 读取。

## 5. 实测结果

> 验证以 GitHub Actions 为准；WSL 仅用于部署/运维，WSL 记录为历史参考，不再作为验收步骤。

### 5.1 WSL（历史记录，Milvus v3.0.8，鉴权开启）

环境：Ubuntu 24.04.1 WSL2，`/home/milvus/.venv`（Python 3.12.3、`pymilvus==3.0.7`、`pillow>=10.0`、`remotezip`）。

- `pytest -q -p no:cacheprovider`：`17 passed in 39.32s`（原 15 项 + 高像素辅助测试 2 项）。
- `BENCH_SAMPLES=16 BENCH_GRID=32 python -m vector_db_learning.high_res_benchmark`（通过 ScienceDB HTTP Range 抽样 16 张，9 train / 7 test）：
  - 每张 1024×1024 PNG，平均 1,904,353.9 bytes；
  - Milvus 入库 16 行，耗时 0.53 s；HNSW（3072 维）/COSINE；
  - 查询变体：同尺寸 JPEG(q=85)；
  - **Recall@1 = 1.0，Recall@3 = 1.0，按 URI 取回原图 sha256 校验 16/16 通过**；
  - 检索延迟：avg 17.522 ms，p50 16.931 ms，p95 19.985 ms（单请求，含 gRPC 往返）。
  - 前 3 个查询 score：0.999993 / 0.999985 / 0.999989。

### 5.2 GitHub Actions（手动 workflow）

实测：workflow `High-Res Image Benchmark (GZMH-GLAND)`，run `52651090951`（commit `133b8c0`，`workflow_dispatch`，输入 `samples=32`、`grid=32`），job **成功，耗时 2 分 20 秒**：

- 使用 edidada 账号触发：`gh workflow run high-res-benchmark.yml --repo edidada/vector-db-learning -f samples=32 -f grid=32`；
- runner 上通过 `remotezip` HTTP Range 读取 zip 中央目录（共 1,420 条 `img/` PNG），抽样 **32 张**（23 train / 9 test），每张 1024×1024 PNG，平均 **1,920,893.9 bytes**，未下载 2.68 GB 整包；
- Milvus v3.0.8 standalone 开启鉴权（`MILVUS_TOKEN=root:Milvus`），入库 32 行 3072 维向量（HNSW/COSINE），入库耗时 **1.215 s**；
- 同尺寸 1024×1024 JPEG(q=85) 变体查询：**Recall@1 = 1.0，Recall@3 = 1.0，按 URI 取回原图 sha256 校验 32/32 通过**；
- 检索延迟：avg **13.994 ms**，p50 **13.92 ms**，p95 **14.389 ms**；
- 前 3 个查询 score：0.999987 / 0.999993 / 0.999979；
- artifact：`gzhm-gland-high-res-benchmark`（包含 `high-res-benchmark.txt`、容器日志、healthz 与 `docker ps -a`）。

同 commit 的默认主 CI（`Milvus Standalone CI`，run `52650725713`）也通过：`17 passed in 39.33s`（新增 2 个高像素辅助测试，默认 CI 不下载 GZMH-GLAND）。

## 6. 问题与边界

| # | 问题/边界 | 处理方式 |
| --- | --- | --- |
| 1 | 完整 GZMH-GLAND zip 2.68 GB，不适合默认 PR CI | 拆成手动 `workflow_dispatch`；默认 PR CI 仍只跑 4 张合成图的 192 维测试；高像素 workflow 用 HTTP Range 只读抽样子集 |
| 2 | ScienceDB 是单一文件 zip，普通下载需整包 | 用 `remotezip` 读取中央目录 + Range 读取指定 `img/...png`；也支持 `GZMH_ZIP_PATH` 本地完整 zip |
| 3 | 掩码 `mask_color/` 不参与检索 | 只选 `img/` 下 PNG，掩码跳过；后续做分割/多模态检索再扩展 |
| 4 | 3072 维像素网格不是语义特征，病理图跨图相似度有限 | 本测试定位为高像素解码、3072 维向量入库/检索、URI 回取链路和延迟基线；语义检索需换 CLIP/SigLIP 等模型并重建 collection |
| 5 | 病理数据领域单一，且为公开医学数据 | 仅用于向量库工程测试；引用 GZMH-GLAND 论文与 DOI，遵循 CC BY 4.0 |
| 6 | GitHub runner 到 ScienceDB 的网络稳定性 | 手动任务支持重跑；若 Range 读取失败可用 `GZMH_ZIP_PATH`（本地 zip）或把样本数调小；工作流保留 30 分钟超时与日志 artifact |

## 7. 操作结论

- 已取消 MLRSNet 接入（其“高分辨率”是空间分辨率 0.1–10 m、像素固定 256×256），改用 **GZMH-GLAND V3** 做真实高像素（1024×1024 PNG、1420 张、CC BY 4.0）向量化测试。
- 接入方式为**手动触发 workflow + HTTP Range 抽样子集**，不增加默认 PR CI 的大数据下载，也不把数据集提交进公开仓库。
- WSL 实测已跑通：17 项 pytest 通过，16 张 1024×1024 样本以 3072 维向量入库 Milvus，JPEG 变体查询 Recall@1=1.0，URI 取回原图 sha256 全部一致。
- GitHub Actions 手动 workflow 实测已跑通（run `52651090951`，2m20s）：HTTP Range 抽样 32 张 1024×1024 图，3072 维入库与检索 Recall@1=1.0，sha256 校验 32/32 通过；默认 PR CI 仍保持轻量（17 passed）。
- 后续验收只在 GitHub Actions 上执行，不在 WSL 重复跑 pytest/benchmark；WSL 仅保留 Milvus 服务与 Attu 连接用途。