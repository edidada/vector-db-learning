# 向量数据库 vs 关系数据库（RDBMS 视角）

写给有 MySQL / PostgreSQL 经验、第一次接触向量数据库的读者。核心结论先放在前面：

> **关系数据库解决“精确匹配 + 事务一致性”，向量数据库解决“高维向量的近似最近邻检索”。**
> Milvus 之类的向量库在概念上像“只能按相似度排序、没有 JOIN、没有多语句事务的单表引擎”，
> 但它在向量索引、水平扩展和混合检索上的能力是 RDBMS 的 B+ 树做不到的。

---

## 1. 一张表看懂概念映射

| RDBMS（MySQL / PostgreSQL） | Milvus | 说明 |
| --- | --- | --- |
| 实例 / database | Milvus 实例 / database | Milvus 2.4+ 支持多 database |
| table | collection | 一张表 = 一个 collection |
| row | entity | 一行 = 一条实体 |
| column | field | 字段有强类型：INT64 / VARCHAR / FLOAT_VECTOR 等 |
| 主键 PRIMARY KEY | 主键字段（`is_primary=True`） | 支持 INT64 / VARCHAR；`auto_id` 类似自增主键 |
| 普通二级索引 | 标量索引（INVERTED / STL_SORT / Trie 等） | 加速过滤条件，如 `category == "vector-db"` |
| B+ 树 / 全文索引 | HNSW / IVF / DiskANN 等向量索引 | 存的是高维向量，按“距离”排序候选集 |
| `WHERE` | filter expression | 布尔表达式，语法类似 SQL WHERE 的子集 |
| `ORDER BY embedding <=> :q LIMIT k` | `search(data=[q], limit=k)` | 返回近似最近的 Top-K，**分数越小/越大取决于度量** |
| `COUNT(*)` | `query(output_fields=["count(*)"])` | 支持带 filter 统计 |
| 分区表 | partition / partition key | 按条件裁剪扫描范围 |
| 视图 | alias（别名） | 只是别名，不是可计算视图 |
| JOIN | 无 JOIN | 需要应用层拼装，或在写入时把过滤字段冗余进 collection（反范式） |
| 事务 BEGIN/COMMIT、ACID、MVCC | 无多语句事务 | 单条 insert/upsert/delete 是一次 RPC，没有跨行事务 |
| 隔离级别 | consistency level | Strong / Session / Bounded / Eventually |
| `mysqldump` / 逻辑备份 | 快照 / 导入工具 / 外部表 | Milvus 3.0 支持 Snapshot、External Collection 等 |
| `ALTER TABLE ADD COLUMN` | 3.0 起支持在线加列、回填、删列 | 早期版本改 schema 往往要重建 collection |

---

## 2. 数据模型：表结构、主键、向量字段

关系数据库的列都是标量类型；Milvus 的 collection 里通常有一列 **`FLOAT_VECTOR(dim)`**，它和其他标量列放在同一行里。本仓库 `src/vector_db_learning/store.py` 建的表等价于：

```sql
CREATE TABLE kb_docs (
  doc_id          BIGINT PRIMARY KEY,
  title           VARCHAR(128),
  category        VARCHAR(64),
  published_year  BIGINT,
  content         VARCHAR(1024),
  embedding       VECTOR(8)          -- 8 维 float 向量，实际常见 384 ~ 3072 维
);
CREATE INDEX idx_category ON kb_docs(category);
-- embedding 列上建 HNSW 向量索引（等价于“向量列上的索引”）
```

对应的 Milvus schema 代码：

```python
schema = client.create_schema(enable_dynamic_field=False, auto_id=False)
schema.add_field("doc_id", DataType.INT64, is_primary=True)
schema.add_field("title", DataType.VARCHAR, max_length=128)
schema.add_field("category", DataType.VARCHAR, max_length=64)
schema.add_field("published_year", DataType.INT64)
schema.add_field("content", DataType.VARCHAR, max_length=1024)
schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=8)
```

从 RDBMS 视角要注意的差异：

- **向量维度是 schema 的一部分**。`dim` 必须和 Embedding 模型输出维度严格一致，写入维度不对会直接报错（`test_server_rejects_wrong_dimension` 验证了这一点）。
- **没有动态类型、没有隐式转换**。`VARCHAR` 要声明 `max_length`；写错类型或漏字段会报错。
- **反范式是常态**。因为不能 JOIN，`title`、`category` 这类过滤/展示字段会冗余存进同一个 collection。
- **列是“瘦”的**：适合宽表里的少量标量字段 + 1~N 个向量字段；不适合几十上百列的业务主表。

---

## 3. 查询模型：SQL vs 向量检索

### 3.1 等价的写法对照

| 操作 | SQL（RDBMS） | Milvus（pymilvus `MilvusClient`） |
| --- | --- | --- |
| 建表 | `CREATE TABLE kb_docs (...)` | `create_collection(schema=..., index_params=...)` |
| 插入 | `INSERT INTO kb_docs VALUES (...)` | `insert(collection, [dict, ...])` |
| 主键冲突更新 | `INSERT ... ON CONFLICT (doc_id) DO UPDATE` | `upsert(collection, [row])`（整行覆盖） |
| 主键查询 | `SELECT * FROM kb_docs WHERE doc_id = 1` | `query(collection, ids=[1], output_fields=[...])` |
| 条件查询 | `SELECT ... WHERE category='vector-db' AND published_year>=2025` | `query(collection, filter='category == "vector-db" and published_year >= 2025')` |
| 前缀匹配 | `WHERE title LIKE 'Milvus%'` | `filter='title like "Milvus%"'`（只支持前缀匹配） |
| 计数 | `SELECT COUNT(*) FROM ... WHERE ...` | `query(collection, filter=..., output_fields=["count(*)"])` |
| 删除 | `DELETE FROM ... WHERE doc_id IN (...)` | `delete(collection, ids=[...])` 或 `delete(collection, filter=...)` |
| 按相似度 Top-K | 没有等价写法（`ORDER BY` 只能排序普通列） | `search(collection, data=[q], limit=k, anns_field="embedding")` |
| 过滤 + Top-K | 无（pgvector 用 `ORDER BY embedding <=> :q LIMIT k`） | `search(collection, data=[q], limit=k, filter="category == ...")` |

一个完整的例子（来自本仓库测试）：

```python
# 带过滤的向量检索：WHERE category = 'vector-db' ORDER BY embedding <=> q LIMIT 3
hits = store.search(unit(0), top_k=3, filter_expr='category == "vector-db"')
# hits: [{"doc_id": 2, "score": 0.0, "title": ..., "category": "vector-db", ...}, ...]
```

> pymilvus 3.x 的 `search` 返回的 `Hit` 结构是 `{"doc_id": 2, "distance": 1.0, "entity": {...}}`——主键放在**主键字段名**下（不再是 2.x 的 `"id"`），`score` 是 `distance` 的别名。本仓库 `DocumentStore.search` 已对两种格式做兼容。

### 3.2 根本差异：精确查找 vs 近似最近邻（ANN）

- **RDBMS**：`WHERE id = 42` 通过 B+ 树走 `O(log n)`，结果是**精确**的；`LIKE '%关键词%'` 用不上索引，全表扫。
- **向量库**：`search` 返回的是 **近似** Top-K。以 HNSW 为例，它在一张多层近邻图上贪心行走，用**召回率（Recall@K）**换查询速度。索引参数（`M`、`efConstruction`、查询时的 `ef`）直接决定“速度—召回—内存”三角：
  - `FLAT`：暴力精确，数据量大时慢；
  - `IVF`：先分桶再搜少数桶，建索引快、省内存；
  - `HNSW`：图索引，查询快、召回高、内存大（本仓库默认）。

所以向量库的查询结果**不能当成精确 ORDER BY**：同样的数据换个 `ef` / 重建索引，Top-K 名次可能变化；RDBMS 用户要接受“结果是概率意义上最相似”。

### 3.3 距离度量

RDBMS 没有“距离”概念，Milvus 的 `metric_type` 决定 `score` 的含义：

| metric_type | 含义 | 分值与“更相似”的关系 | 常见场景 |
| --- | --- | --- | --- |
| `COSINE` | 余弦相似度 | 越大越相似（本仓库默认；完全相同 ≈ 1.0） | 文本 embedding |
| `IP` | 内积 | 越大越相似 | 归一化向量、推荐 |
| `L2` | 欧氏距离平方 | 越小越相似 | 图像 / 空间向量 |

> 注意：`score` 的方向随度量类型变化，`COSINE`/`IP` 是“越大越近”，`L2` 是“越小越近”。从 SQL 的 `ORDER BY ASC` 思维切过来，最容易在这里写错排序判断。

### 3.4 没有的东西：JOIN、子查询、通用表达式

- **没有 JOIN**：`query`/`search` 只针对单个 collection。需要关联信息时，要么写入时冗余字段，要么用主键回业务库（PostgreSQL/MySQL）二次查询。
- **filter expression 是 SQL WHERE 的子集**：支持比较、`in`、`like "前缀%"`、`and/or/not`、`json_contains` 等；不支持任意子查询、窗口函数。
- **3.0 的进步**：Milvus 3.0 把 `ORDER BY`、聚合（aggregation）、分面（facets）、`group_by` 等更多数据库能力下沉到引擎内，还支持在线加列/回填/删列、nullable 向量、TTL、快照（Snapshot）与外部表（External Collection）。差距在缩小，但**定位仍是“向量检索 + 标量过滤”**，不是通用 OLTP 数据库。

---

## 4. 一致性、事务与写可见性

这是 RDBMS 老手最容易踩坑的地方。

| 维度 | RDBMS | Milvus |
| --- | --- | --- |
| 事务 | `BEGIN ... COMMIT/ROLLBACK`，跨多行多表 ACID | 无多语句事务；单次 insert/upsert/delete 请求原子执行 |
| 隔离级别 | Read Committed / Repeatable Read / Serializable | consistency level：`Strong` / `Session` / `Bounded` / `Eventually` |
| 写入后立刻读 | 提交后本连接立即可见（RC 及以上） | 默认 `Bounded` 可能有秒级~分钟级延迟（v3.0.7 起 Bounded 陈旧窗口默认 60s）；要 read-your-writes 用 `Strong` 或 `Session` |
| 更新语义 | `UPDATE ... SET col=... WHERE pk=...` 改单列 | 本仓库用 `upsert` 整行覆盖；不支持 RDBMS 式局部 UPDATE 语义（新版本有 partial update 能力，但建模上应按整行理解） |
| 删除 | 行删除，vacuum/undo 回收 | 标记删除，查询立即可见但磁盘空间要等 compaction 回收 |
| 回滚 | 事务回滚 | 无回滚，写错了要再写一次正确的数据（upsert/delete） |

本仓库为了贴近 RDBMS 使用直觉，collection 统一用 `consistency_level="Strong"`，所以测试里 `insert` 之后马上 `query` / `search` 都能读到（`test_upsert_is_insert_on_conflict` 等）。生产里如果追求吞吐，可以把检索类流量放宽到 `Bounded`，但要在业务上接受短暂延迟。

**从 RDBMS 迁移时的建议**：把 Milvus 当成“可检索的二级索引/搜索引擎”，**源数据（标题、权限、订单、状态机）仍放在 PostgreSQL/MySQL 里**，Milvus 只存向量 + 过滤/展示需要的冗余字段，用主键对齐。

---

## 5. 索引与性能：内存账要提前算

RDBMS 里加索引通常是 DBA 的事，内存估算相对线性；向量库的内存账更夸张：

- 原始向量：`条数 × 维度 × 4 字节`。例如 1000 万条 × 1536 维 ≈ **61 GB**。
- HNSW 图结构还会额外占内存（每层邻居列表，`M` 越大越多），通常再叠加几十个百分点。
- 因此选型时先算：数据量、维度、是否能量化（int8/binary 量化）、能否用磁盘索引（DiskANN）。

不同索引的取舍（背诵版）：

| 索引 | 精确性 | 查询速度 | 内存 | 适用 |
| --- | --- | --- | --- | --- |
| FLAT | 精确 | 慢（线性） | 低 | 小数据量 / 过滤后候选少 |
| IVF | 近似 | 中 | 中 | 数据量大、变化不频繁 |
| HNSW | 近似、召回高 | 快 | 高 | 生产默认选择之一（本仓库使用） |

另外，**标量过滤和向量检索的组合**是向量库特有的性能问题：过滤条件选择性很高（比如只剩几十行符合）时，引擎可能在“先过滤再暴力算距离”和“先 HNSW 搜再后过滤”之间切换，前者可能变成全表扫，后者可能召回不足。RDBMS 优化器帮你选执行计划，向量库需要你了解策略并根据数据分布调参/分区。

---

## 6. 混合检索：向量库的“全文索引 + 排序”

RDBMS 的全文检索（`LIKE`、`MATCH ... AGAINST`、PostgreSQL `tsvector`）和向量检索解决不同问题：

- **BM25 / 关键词检索**：擅长精确术语、人名、型号、代码符号；
- **向量检索**：擅长同义改写、语义相近；
- **混合检索**：两路召回后融合（RRF、加权、Rerank 模型）。

Milvus 内置 BM25 稀疏向量函数、`hybrid_search` + `ranker`（RRF / 加权 / 模型重排）等能力，这部分在 RDBMS 里通常要外接 Elasticsearch / OpenSearch 才能做到。

---

## 7. 选型：什么时候继续用 RDBMS，什么时候上 Milvus

| 场景 | 推荐 |
| --- | --- |
| 业务数据本来就在 PostgreSQL，数据量 < 百万级，想用 SQL 事务 + 联合查询 | **pgvector**（一个扩展搞定，不引入新组件） |
| 十亿级向量、高吞吐、水平扩展、多索引类型、混合检索、在线扩列 | **Milvus**（分布式或 standalone） |
| 极低延迟、内存预算充足、向量规模不大 | Redis（RediSearch / vector sets） |
| 单机 demo / 快速验证想法 | Chroma、Faiss、Milvus Lite（`pymilvus` 内置本地文件模式） |

一句话判断：**需要强事务、复杂 JOIN、报表聚合 → 留在 RDBMS；需要大规模语义检索 → 上专用向量数据库，并用 RDBMS 做主数据源。**

---

## 8. 本仓库代码与测试的对应关系

`src/vector_db_learning/store.py` 中每个方法都在 docstring 里写了等价 SQL：

| 方法 | 等价 SQL | 对应测试 |
| --- | --- | --- |
| `ensure_collection` / `describe` | `CREATE TABLE` / `DESCRIBE` | `test_schema_fields_created` |
| `insert` | `INSERT INTO` | `test_insert_and_count` |
| `query(filter_expr=...)` | `SELECT ... WHERE` | `test_query_with_where_and_primary_key`、`test_query_prefix_like` |
| `query(ids=...)` | `SELECT ... WHERE pk IN (...)` | 同上 |
| `count(filter_expr=...)` | `SELECT COUNT(*)` | `test_insert_and_count` |
| `search` | `ORDER BY embedding <=> q LIMIT k` | `test_vector_search_returns_nearest_neighbor` |
| `search(filter_expr=...)` | 带过滤条件的 Top-K | `test_filtered_search_only_returns_matching_rows` |
| `upsert` | `INSERT ... ON CONFLICT DO UPDATE` | `test_upsert_is_insert_on_conflict` |
| `delete(ids/filter_expr)` | `DELETE ... WHERE` | `test_delete_by_ids_and_filter` |

测试运行在真实的 Milvus standalone 上（GitHub Actions 中先部署 `milvusdb/milvus:v3.0.8` 再执行 `pytest`），部署细节见 [milvus-standalone-github-actions.md](./milvus-standalone-github-actions.md)。

### 8.1 Qdrant 对照实现

`src/vector_db_learning/qdrant_store.py` 中的 `QdrantDocumentStore` 提供了同一套 DAO 语义的 Qdrant 版本，差异主要有：

- 过滤条件从 Milvus 的表达式字符串换成 Qdrant 的 `models.Filter`（`must` / `should` / `must_not` + `FieldCondition`）；
- 标量过滤字段通过 `create_payload_index` 建 KEYWORD / INTEGER 索引，payload 本身无固定 schema；
- 主键 id 直接映射到 point id，写入以 `upsert` 为主语义；
- 鉴权使用 `api_key` 请求头，而非 Milvus 的 `token=user:password`。

对应测试 `tests/test_qdrant_store.py`（11 项）在 GitHub Actions 的 `qdrant-ci.yml` 中针对真实 Qdrant v1.21.0 执行，详细步骤与结果见 [qdrant-github-actions.md](./qdrant-github-actions.md)。

---

## 9. RDBMS 老手的常见踩坑清单

1. **以为 insert 完马上能查到**：默认一致性不是强一致，检索类查询用 `Strong` 或 `Session`。
2. **以为可以 `UPDATE` 某一列**：按整行 `upsert` 建模；局部更新有额外能力但别依赖它做业务状态机。
3. **以为有 JOIN**：不能关联表；写入时冗余字段，或拿主键回 RDBMS 查。
4. **把 `LIKE '%词%'` 当全文检索**：Milvus 的 `like` 只支持前缀匹配 `"词%"`，全文检索用 BM25 函数 / 稀疏向量。
5. **维度写错或换模型不重建**：维度必须与 embedding 模型一致，换模型=新维度+全量重灌数据。
6. **以为 delete 后磁盘立刻释放**：逻辑删除立即可见，空间靠 compaction 回收。
7. **把 `score` 当 SQL 字段排序**：`COSINE`/`IP` 越大越相似，`L2` 越小越相似。
8. **忽略过滤选择性**：过滤条件很挑数据时，向量检索可能退化或召回下降，需要压测确认。