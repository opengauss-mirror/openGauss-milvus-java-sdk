# 向量搜索

`OpenGaussMilvusClient.search(SearchReq)` 支持官方 `FloatVec`、`Float16Vec`、`BFloat16Vec`、`BinaryVec`、`SparseFloatVec` 以及文本检索 `EmbeddedText`，返回官方 `SearchResp`。同时支持精确距离检索（`FLAT`/`BIN_FLAT`/`SPARSE_EXACT`）、物理 ANN 索引（`HNSW`/`IVF_FLAT`/`BIN_IVF_FLAT`）及原生 `BM25` 文本搜索。

## 基本搜索示例

完整创建集合、建索引、插入并覆盖 `L2`/`IP`/`COSINE` 检索的示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java)：

```java
SearchResp result = client.search(SearchReq.builder()
        .collectionName(name)
        .data(Collections.singletonList(new FloatVec(new float[] {1F, 0F})))
        .limit(3)
        .outputFields(Arrays.asList("id", "title"))
        .build());
List<SearchResp.SearchResult> hits = result.getSearchResults().get(0);
```

- **结果读取**：`getSearchResults()` 按输入 query 顺序分组返回结果（未命中或空集合保留对应空列表）。每条 `SearchResult` 通过 `getId()` 读取主键、`getPrimaryKey()` 读取主键字段名、`getScore()` 读取 `Float` 分数、`getEntity()` 读取显式请求的投影字段。
- **投影差异**：`search` 不会自动把主键字段放入 `getEntity()`，如需在 `entity` 中返回主键请在 `outputFields` 中显式指定。

### 指标与排序方向

| 指标 | 分数含义 | 排序方向 |
| --- | --- | --- |
| `L2` | 平方欧氏距离 | 分数越小越相似（升序） |
| `IP` | 向量内积 | 分数越大越相似（降序） |
| `COSINE` | 余弦相似度 | 分数越大越相似（降序；查询不可使用全零向量） |
| `HAMMING` / `JACCARD` | 二进制向量汉明/杰卡德距离 | 分数越小越相似（升序） |
| `BM25` | 文本相关性得分（非负） | 分数越大越相关（降序） |

## `SearchReq` 参数规范

| 参数 | 支持范围说明 |
| --- | --- |
| `collectionName` / `databaseName` | 已加载集合名称（或别名）；`databaseName` 支持单次覆盖逻辑库 |
| `data` | `1..16384` 个与字段类型及维度匹配的查询对象，不允许空列表 |
| `annsField` | 单向量集合可省略；多向量集合**必填**，指定目标向量字段 |
| `metricType` | 省略时自动沿用目标字段索引指标；显式指定时须与索引一致 |
| `limit` / `offset` | `limit > 0`，`offset >= 0`，且单条 query 候选窗口 `limit + offset <= 16384` |
| `topK` | 建议使用 `limit`；同时传入 `topK` 时须等于 `0` 或与 `limit` 一致 |
| `outputFields` | 支持声明字段、顶层动态字段或 `["*"]`/`["$meta"]`（动态字段在 `search` 通配符下保留 `$meta` 容器） |
| `consistencyLevel` | 支持省略或 `STRONG`、`SESSION`、`BOUNDED`、`EVENTUALLY` |
| `filter` / `filterTemplateValues` | 支持标量、`JSON`、`ARRAY` 与动态条件过滤（在计算候选窗口前先过滤并排除已删除行） |
| `searchParams` | 支持扁平 Map：`radius`、`range_filter`、`ef`、`nprobe` |
| `groupByFieldName` / `groupSize` / `strictGroupSize` | 按声明标量字段分组取最优行（`groupSize` 省略或 `1`） |
| `roundDecimal` | `-1`（不舍入）或 `0..6`（仅对最终返回分数按 `HALF_UP` 舍入） |

### 重复主键与候选窗口规则

对于同一主键通过 `insert` 保留多个历史物理版本的集合，每条 query 先从有效可见版本中按距离选出 `limit + offset` 条候选，再按逻辑主键去重并应用 `offset`（因此同一主键多个版本均进入前 `limit + offset` 时最终返回条数可能少于 `limit`；如需唯一最新版本覆盖请使用 `upsert`）。过滤条件与 `partitionNames` 均在构建候选窗口之前生效。

## FP16与BF16查询

对于 `DataType.Float16Vector` 与 `DataType.BFloat16Vector` 字段，写入与返还规则见 [低精度向量](12_Milvus_Object_Conversion_Rules.md#低精度向量)，完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java)。

- **专用向量查询**：支持使用 `new Float16Vec(List<Float>)` 或 `new BFloat16Vec(List<Float>)`（导入自 `io.milvus.v2.service.vector.request.data`）。
- **使用 `FloatVec` 查询**：同样支持直接传入 `FloatVec` 查询 `Float16Vector` 或 `BFloat16Vector` 字段。需注意使用 `FloatVec` 查询 `BFloat16Vector` 时按截断低 16 位方式量化，而 `BFloat16Vec(List<Float>)` 按舍入规则量化；如需严格一致的量化行为建议统一使用专用类型。

## 二进制与稀疏向量检索

- **二进制向量（`BinaryVector`）**：支持 `IndexType.BIN_FLAT`（精确距离）与 `MetricType.HAMMING` / `JACCARD`，查询传入 `new BinaryVec(byte[])` 或 `ByteBuffer`。对于全零向量之间的 `JACCARD` 查询，SDK 会按 `0` 处理；物理索引支持及全零限制见下节（完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java)）。
- **稀疏向量（`SparseFloatVector`）**：支持 `SPARSE_INVERTED_INDEX`、`SPARSE_WAND`、`AUTOINDEX` 配合 `IP` 走精确稀疏内积检索（内部 execution 标记 `SPARSE_EXACT`）。查询传入 `new SparseFloatVec(SortedMap<Long, Float>)`，支持 `0..16000` 条目、0 基坐标 `0..999,999,999` 与有限浮点权重（`drop_ratio_search` 可省略或传 `0`；完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java)）。

## 物理HNSW与IVF索引

调用 `createIndex` 创建物理索引时，SDK 按下表映射创建对应的数据库索引结构；使用 `AUTOINDEX` 时，稠密向量自动创建 `HNSW`（`M=16`, `efConstruction=128`），二进制向量自动创建 `BIN_IVF_FLAT`（`HAMMING`, `nlist=100`），普通稀疏向量走精确内积检索，`BM25` 字段创建文本索引（完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleCollection.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleCollection.java)）：

| 向量字段类型 | 支持 `IndexType` | 支持 `MetricType` | 约束说明 |
| --- | --- | --- | --- |
| `FloatVector`、`BFloat16Vector` | `HNSW` / `IVF_FLAT` | `L2`、`IP`、`COSINE` | 维度上限 `2000` |
| `Float16Vector` | `HNSW` / `IVF_FLAT` | `L2`、`IP`、`COSINE` | 维度上限 `4000` |
| `BinaryVector` | `BIN_IVF_FLAT` | `HAMMING` | 仅支持 `HAMMING` |

二进制及普通稀疏向量不支持 HNSW 请求；SDK 明确拒绝。二进制精确检索使用 BIN_FLAT（HAMMING/JACCARD），普通稀疏使用精确 IP。

```java
Map<String, Object> options = new LinkedHashMap<>();
options.put("M", 8);
options.put("efConstruction", 64);

client.createIndex(CreateIndexReq.builder()
        .collectionName(name)
        .indexParams(Collections.singletonList(IndexParam.builder()
                .fieldName("embedding")
                .indexName("neighbors")
                .indexType(IndexParam.IndexType.HNSW)
                .metricType(IndexParam.MetricType.L2)
                .extraParams(options)
                .build()))
        .build());
```

### 索引参数默认值与约束

| 索引参数 | 取值范围与默认值 |
| --- | --- |
| HNSW `M` | 整数 `2..100`，默认 `16` |
| HNSW `efConstruction` | 整数 `M..1000`，省略时为 `max(64, M)` |
| IVF `nlist` | 整数 `1..32768`，默认 `128`（IVF 建议在写入代表性样本数据后再建索引） |

登记及 describe 保留上述逻辑参数；数据库要求物理 `ef_construction >= 2*M`，创建和核对物理索引时使用 `max(2*M, efConstruction)`。

- **索引管理与描述**：可通过 `listIndexes` 查看索引名列表，通过 `describeIndex` 查看算法、指标、参数、`Finished` 状态与扩展执行方式属性（`adapter_execution` 为 `ANN` / `EXACT` / `BM25`）。删除或更换索引前需先释放集合或全部分区，再调用 `dropIndex` 后重建。

## 范围、分组、舍入与搜索调参

完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java)：

```java
Map<String, Object> range = new LinkedHashMap<>();
range.put("radius", 5);
range.put("range_filter", 1);

SearchResp result = client.search(SearchReq.builder()
        .collectionName(name)
        .data(Collections.singletonList(new FloatVec(Arrays.asList(0F, 1F))))
        .searchParams(range)
        .limit(5)
        .roundDecimal(2)
        .build());
```

| 参数 | 规则与说明 |
| --- | --- |
| `radius` / `range_filter` | `range_filter` 须与 `radius` 配合使用且区间方向合法：`L2`/`HAMMING`/`JACCARD` 为 `range_filter <= score < radius`（`L2` 边界非负）；`IP`/`COSINE` 为 `radius < score <= range_filter` |
| `ef` | 仅物理 `HNSW` 有效；整数 `1..1000`，仅在当前搜索事务内局部生效 |
| `nprobe` | 仅 `IVF_FLAT` / `BIN_IVF_FLAT` 有效；整数 `1..nlist`，仅在当前搜索事务内局部生效 |
| `groupByFieldName` | 按声明标量字段（整数/`Bool`/`VarChar`，不支持浮点、`JSON`、`ARRAY`、动态字段）每组取距离最优的一条结果，再执行分页；分组字段需显式列在 `outputFields` 中才会出现在 `entity` 中 |
| `groupSize` / `strictGroupSize` | 仅配合分组使用，`groupSize` 可省略或传 `1`；`strictGroupSize` 支持 `true`/`false` |
| `roundDecimal` | `-1`（不舍入）或 `0..6`（`HALF_UP`），仅作用于最终返回分数的展示精度，不影响范围判定与排序 |

> **超时控制**：单次 `search` 请求共享连接配置的 `queryTimeoutSeconds` 执行超时预算；数据库服务端若配置了更短的 `statement_timeout`，以服务端配置为准。

## 有限V2搜索迭代器

`searchIteratorV2(SearchIteratorReqV2)` 返回实现 `AutoCloseable` 的 `org.opengauss.milvus.iterator.OpenGaussSearchIterator`（完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java)）：

```java
try (OpenGaussSearchIterator iterator = client.searchIteratorV2(SearchIteratorReqV2.builder()
        .collectionName(name)
        .vectors(Collections.singletonList(new FloatVec(Arrays.asList(0F, 1F))))
        .limit(7)
        .batchSize(3)
        .outputFields(Collections.singletonList("title"))
        .build())) {
    List<SearchResp.SearchResult> page;
    while (!(page = iterator.next()).isEmpty()) {
        // 消费本批搜索结果
    }
}
```

- **核心约束**：`vectors` 须恰含 1 个向量对象；`limit` 必须显式设为 **`1..16384`**（不支持 `-1` 无界搜索）；`batchSize` 为 `1..16384`；支持常规 `filter`、范围、分组、`ef`/`nprobe` 及 `roundDecimal`（不支持 `offset`）；`topK` 必须与 `limit` 相等，不适用普通 `search` 的 `topK=0` 例外（官方 Builder 的 `limit(...)` 会同步设置 `topK`）。
- **生命周期与槽位**：创建完成即生成受限结果视图，后续切换逻辑库或修改集合数据不影响已生成的分页结果；不长期占用额外数据库连接，与 `queryIterator` 共用单客户端最多 **8 个** 活跃迭代器登记槽；`queryTimeoutSeconds` 覆盖创建与 `next()` 消费阶段，请使用 `try-with-resources` 及时释放。

## BM25文本搜索

集合需先通过 `FunctionType.BM25` 定义文本字段与生成稀疏输出字段映射，并为输出字段创建 `SPARSE_INVERTED_INDEX` 或 `AUTOINDEX`（`metricType = BM25`），详见 [BM25 函数集合](03_Collection_Management.md#bm25函数集合) 与 [`examples/src/main/java/org/opengauss/milvus/example/ExampleHybrid.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleHybrid.java)：

```java
import io.milvus.v2.service.vector.request.data.EmbeddedText;

SearchResp result = client.search(SearchReq.builder()
        .collectionName(name)
        .annsField("sparse")
        .data(Arrays.asList(new EmbeddedText("database"), new EmbeddedText("absent")))
        .limit(3)
        .outputFields(Collections.singletonList("text"))
        .build());
```

- **请求与参数约束**：每批支持 `1..128` 个非空白文本（单条不超过 `65535` UTF-8 字节，禁止包含 NUL 字符），不支持在该入口传入向量对象、分组或非空 `searchParams`；支持标量/结构过滤、`partitionNames`、`limit`/`offset`、显式字段投影与 `roundDecimal`。
- **索引参数**：`createIndex` 时 `extraParams` 支持配置 `bm25_k1`（范围 `0..3`，默认 `1.2`）和 `bm25_b`（范围 `0..1`，默认 `0.75`）。
- **语料与检索说明**：全文语料自动纳入集合内全部有效非 `NULL` 文本（含空字符串），`delete` / `upsert` / `truncateCollection` 等变更会在同事务内自动刷新语料索引；召回范围仍受 `partitionNames` 与 `filter` 限制，未命中返回空组。如需融合 BM25 与稠密向量多路结果，请使用 [混合检索](13_Hybrid_Search.md)。

## 常见搜索问题

| 错误 / 现象 | 排查建议 |
| --- | --- |
| `Collection is not loaded` | 确认集合或目标分区已建立索引并调用加载接口 |
| `Search metric conflicts with the index` | 请求 `metricType` 须与该向量字段已登记的索引指标一致 |
| `Search requires 1..16384 matching vector queries` | `data` 不能为空且不超过 `16384` 条；向量类型与维度须与字段定义匹配 |
| `Search window requires 1..16384 candidates` | 确保 `limit > 0`、`offset >= 0` 且 `limit + offset <= 16384` |

普通稀疏索引 `SPARSE_INVERTED_INDEX` / `SPARSE_WAND` 接受 `extraParams.drop_ratio_build`，范围 `[0,1)`，默认 `0.0`。登记和 `describeIndex.extraParams` 保留该逻辑配置；SQL仍执行精确IP，不删除或丢弃向量条目。未知构建参数和越界/非有限值明确拒绝。
