# 集合、Schema 与加载管理

> 准备步骤见 [安装指南](01_Installation.md)。

通过官方 `CreateCollectionReq` 定义与管理集合。创建集合时，SDK 会在同一事务内创建[存储表及集合元数据](Shared_Storage.md)；若请求中附带 `indexParams`，会在基础集合提交后分步创建索引并按条件自动加载。请统一使用 SDK 接口管理集合，勿直接操作底层数据库表或元数据对象。

## 显式 Schema 建集合

下文均为复用已有 `client` 与集合的操作片段，不是独立演示程序；`name` 应使用 [快速开始](01_QuickStart.md#完整接入示例) 的随机临时集合名。组合为完整演示时，基础集合创建成功后须立即进入 `try/finally`，将建索引、加载与读写放入 `try`，在 `finally` 中删除集合；别名示例中的 `items_v1` / `items_v2` 等为已有集合的占位名，临时演示须替换为随机名称并先清理别名再删除集合。

完整建集合、检查与清理示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleCollection.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleCollection.java)：

```java
import io.milvus.v2.common.ConsistencyLevel;
import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;

CreateCollectionReq.CollectionSchema schema = client.createSchema();
schema.addField(AddFieldReq.builder().fieldName("id").dataType(DataType.Int64)
        .isPrimaryKey(true).autoID(false).build());
schema.addField(AddFieldReq.builder().fieldName("title").dataType(DataType.VarChar)
        .maxLength(256).build());
schema.addField(AddFieldReq.builder().fieldName("embedding").dataType(DataType.FloatVector)
        .dimension(2).build());

client.createCollection(CreateCollectionReq.builder()
        .collectionName(name)
        .collectionSchema(schema)
        .consistencyLevel(ConsistencyLevel.STRONG)
        .build());
```

显式传入 `collectionSchema` 且未传 `indexParams` 时，集合创建后处于未加载状态（`loaded=false`）：可直接写入（`insert`），但读取和检索前需先创建向量索引并调用 `loadCollection`。

### Schema 与参数规则

| 参数 / 字段 | 约束说明 |
| --- | --- |
| `collectionName` | 1..255 个 ASCII 字母、数字或下划线，且首字符非数字 |
| 字段名 | 1..63 个 UTF-8 字节，须以 Unicode 字母开头（不含 `_`）、后续允许 Unicode 字母/数字/`_`，不含 NUL 字符，且不得为 11 个不区分大小写的过滤保留字（`and`/`or`/`not`/`in`/`like`/`is`/`null`/`none`/`true`/`false`/`exists`），Schema 内唯一 |
| `collectionSchema` | 1..64 个字段，须包含 1 个主键（`Int64` 或 `VarChar`）及 1..4 个向量字段 |
| `enableDynamicField` | 控制是否允许写入未声明动态键 |
| `dimension` | 快速建集合时为 `1..2000`。显式 Schema 中，稠密向量字段（`FloatVector`、`Float16Vector`、`BFloat16Vector`）为 `1..16000`，物理索引另有维度限制。`BinaryVector` 为 8..32768 且须为 8 的倍数；`SparseFloatVector` 不声明该参数 |
| `maxLength` | 每个 `VarChar` 字段必填，范围为 1..65535（按 UTF-8 字节数校验） |
| `autoID` | 支持配置在 `Int64` 或 `VarChar` 主键字段上；集合级与字段级设置须一致；`VarChar` AutoID 使用独立序列（`maxLength >= 20` 输出十进制、`< 20` 输出小写 base36），支持整批省略或整批显式传入主键 |
| `consistencyLevel` | 默认 `BOUNDED`，支持 `STRONG`、`SESSION`、`BOUNDED`、`EVENTUALLY` |
| `indexParams` | 显式指定 `collectionSchema` 时可选，支持一次附加最多 4 个向量字段的独立索引；若覆盖全部向量字段则自动加载集合 |

## 快速建集合

对于仅含“主键 + 单向量”的简单场景，可不传 `collectionSchema` 直接快速创建（支持设置 `dimension`、`primaryFieldName`、`vectorFieldName`、`idType`、`maxLength`、`autoID` 及距离指标，关闭动态字段时不可写入未声明字段）：

```java
client.createCollection(CreateCollectionReq.builder()
        .collectionName(name)
        .dimension(2)
        .primaryFieldName("id")
        .vectorFieldName("embedding")
        .enableDynamicField(false)
        .metricType("IP")
        .build());
```

快速建集合时，SDK 默认提交 `AUTOINDEX`，为默认的 `FloatVector` 字段创建物理 `HNSW` 索引（`M=16`、`efConstruction=128`），并自动加载集合。该索引用于近似最近邻（ANN）检索，支持 `L2`、`IP`、`COSINE` 三种距离指标。

受 `HNSW` 索引限制，快速建集合的 `dimension` 范围为 `1..2000`。例如，SDK 会在建表前拒绝 `dimension=2048` 的请求。如需超过 2000 维（最高 16000 维）的稠密向量或精确扫描，请显式传入 `collectionSchema`，并按[索引与加载状态](#索引与加载状态)中的示例使用 `IndexParam.IndexType.FLAT`。

## 描述、列表、判断与删除

| 方法 | 说明 |
| --- | --- |
| `describeCollection(DescribeCollectionReq)` | 返回 `DescribeCollectionResp`，包含主键名、字段列表、稳定字段 ID 及 `CollectionSchema` |
| `hasCollection(HasCollectionReq)` | 判断当前逻辑库中是否存在该受管集合 |
| `listCollections()` | 返回当前逻辑库内的全部受管集合名称 |
| `dropCollection(DropCollectionReq)` | 删除集合数据、关联索引及元数据；集合不存在时幂等返回；存在外部视图或外键等普通依赖时由数据库 RESTRICT 拒绝删除；直接附加在受管表上的索引、触发器及约束随表删除 |

> 标量 `nullable` / `default`、声明 `JSON` / 类型化 `ARRAY` 及动态字段的详细编解码规则见 [Milvus 对象转换规则](12_Milvus_Object_Conversion_Rules.md)。

## 索引与加载状态

以下流程演示了创建集合后的显式建索引、加载、状态查询与释放（完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleCollection.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleCollection.java)）：

```java
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.GetLoadStateReq;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.collection.request.ReleaseCollectionReq;
import io.milvus.v2.service.index.request.CreateIndexReq;

client.createIndex(CreateIndexReq.builder()
        .collectionName(name)
        .indexParams(Collections.singletonList(IndexParam.builder()
                .fieldName("embedding")
                .indexType(IndexParam.IndexType.FLAT)
                .metricType(IndexParam.MetricType.L2)
                .build()))
        .build());
client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
Boolean loaded = client.getLoadState(GetLoadStateReq.builder().collectionName(name).build());
client.releaseCollection(ReleaseCollectionReq.builder().collectionName(name).build());
```

- **索引限制**：每个向量字段最多登记一个索引，单集合最多 4 个；同配置重复建索引幂等成功，冲突配置需先释放集合并调用 `dropIndex` 删除旧索引后重建。物理 ANN 索引（`HNSW` / `IVF` / `AUTOINDEX`）支持列表与调参详见 [向量搜索](06_Vector_Search.md#物理hnsw与ivf索引)。
- **加载控制**：`loadCollection` 要求集合内所有向量字段均已具备有效索引；`releaseCollection` 会关闭读取与搜索入口，但保留已有数据与写入能力；`getLoadState` 返回 `Boolean`，`getLoadStateV2` 返回 `LoadStateLoaded` 或 `LoadStateNotLoad`（支持按分区查询）。
- **状态确认（`flush`）**：

```java
client.flush(io.milvus.v2.service.utility.request.FlushReq.builder()
        .collectionNames(Collections.singletonList(name))
        .waitFlushedTimeoutMs(30000L)
        .build());
```

  所有写入和删除在接口返回前均已提交数据库事务；`flush` 用于校验集合目录与存储可访问状态（支持一次传入 1..1000 个集合名），不会改变集合当前的加载或释放状态。

## 集合别名与同库重命名

别名与集合名称在同一逻辑库内共用命名空间，可用于平滑切换业务读写指向（示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleCollection.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleCollection.java)）：

```java
client.createAlias(CreateAliasReq.builder().collectionName("items_v1").alias("items").build());
client.alterAlias(AlterAliasReq.builder().collectionName("items_v2").alias("items").build());
client.renameCollection(RenameCollectionReq.builder()
        .collectionName("items_v2").newCollectionName("items_current").build());
DescribeAliasResp target = client.describeAlias(DescribeAliasReq.builder().alias("items").build());
ListAliasResp aliases = client.listAliases(ListAliasesReq.builder()
        .collectionName("items_current").build());
client.dropAlias(DropAliasReq.builder().alias("items").build());
```

| 方法 | 行为与约束 |
| --- | --- |
| `createAlias` | 将别名绑定至集合（或解析已有别名后绑定至目标集合）；同一目标重复创建幂等，重名占用时拒绝 |
| `alterAlias` | 原子切换已有别名指向的新目标集合 |
| `dropAlias` | 仅移除别名，不影响目标集合数据；别名不存在时幂等 |
| `describeAlias` / `listAliases` | 查询别名指向的规范集合名称，或列出集合关联的所有别名 |
| `renameCollection` | 仅接收规范集合名（不接收别名），在当前逻辑库内原子更新集合名称并保留数据、索引与已有别名绑定；不支持跨逻辑库移动 |

- 集合已绑定的别名可直接用于读写、检索、建索引、加载/释放与统计；但 `dropCollection` 与 `renameCollection` 禁止直接传入别名，删除集合前须先显式删除其绑定别名。

## 标量字段演进

支持动态向已有集合新增标量/`JSON`/`ARRAY` 字段、扩展 `VarChar` 长度或删除无外部依赖的普通字段（完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleCollection.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleCollection.java)）：

```java
client.addCollectionField(AddCollectionFieldReq.builder()
        .collectionName("items").fieldName("priority")
        .dataType(DataType.Int64).isNullable(true).defaultValue(7L).build());
client.alterCollectionField(AlterCollectionFieldReq.builder()
        .collectionName("items").fieldName("title")
        .property("max_length", "128").build());
client.dropCollectionField(DropCollectionFieldReq.builder()
        .collectionName("items").fieldName("priority").build());
```

- **新增字段（`addCollectionField`）**：支持受支持的标量、`JSON` 与 `ARRAY` 类型，单集合总字段数不超过 64；新增字段须为 `nullable` 或提供合法默认值（支持非空但带默认值），默认值会同步回填至已有历史数据；不允许与已有字段或已存在的动态 JSON 键重名，也不能新增主键或向量字段。
- **修改字段（`alterCollectionField`）**：目前仅支持对 `VarChar` 字段通过 `max_length` 扩大长度（取值 `1..65535`，且不得小于当前长度）。
- **删除字段（`dropCollectionField`）**：按 `fieldName` 或 `fieldId` 删除字段（不可删除主键、全部向量字段或 BM25 函数关联的输入/输出字段）；字段存在外部视图或约束依赖时拒绝删除。每次有效变更都会使 `schemaVersion` 递增。

## BM25函数集合

通过官方 `CreateCollectionReq.Function`（`FunctionType.BM25`）声明文本输入字段与生成稀疏输出字段的函数映射关系（完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleHybrid.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleHybrid.java)）：

- 仅允许声明 1 个 BM25 函数，对应 1 个非主键 `VarChar` 输入字段（开启 `enableAnalyzer(true)`）和 1 个非空 `SparseFloatVector` 生成输出字段（计入每集合最多 4 个向量字段额度，可同时声明其他稠密向量字段）。
- 分词器当前支持默认 `standard` 分析器（`analyzerParams` 省略、空或 `{"type":"standard"}`）。
- 写入（`insert` / `upsert`）时只需填写 `VarChar` 文本字段，不可填写或显式传入生成输出字段；生成输出字段仅用于指定检索目标（`annsField`），不支持出现在 `outputFields` 投影或过滤条件中。
- BM25 文本字段支持 `alterCollectionField` 扩展 `max_length`，但函数输入与生成输出字段均不允许删除。具体检索与索引构建用法见 [BM25 文本搜索](06_Vector_Search.md#bm25文本搜索)。

## 多向量字段和独立索引

单集合显式 Schema 支持声明 **1..4 个** 独立向量字段，各自校验类型与维度；每个向量字段单独建立一个索引，索引名在集合内唯一（完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleHybrid.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleHybrid.java)）：

- **索引创建规则**：`CreateCollectionReq.indexParams` 与 `createIndex(CreateIndexReq)` 均支持一次传入 1..4 个不同字段的索引配置。建集合时若索引阶段失败，已创建的基础集合会保留（处于未加载状态），后续可直接调用 `createIndex` 补齐索引并 `loadCollection`。
- **索引查询与删除**：`listIndexes` 不传 `fieldName` 返回全部索引名；`describeIndex` 支持按 `fieldName` 或 `indexName` 筛选；`dropIndex` 需先释放集合或全部已加载分区，存在多个索引时须明确指定要删除的字段或索引名。
- **检索规则**：在多向量集合上执行 `search` 或 `searchIteratorV2` 时，必须显式指定 `annsField`；如需跨字段联合召回与融合排序，请使用 [混合检索](13_Hybrid_Search.md)。

## 常见错误说明

| 错误信息 / 现象 | 处理建议 |
| --- | --- |
| `Schema requires one primary and one supported vector field` | 核对 Schema 是否恰含 1 个主键字段与 1..4 个受支持向量字段 |
| `Create a vector index before loading` | 显式建表后请先为所有向量字段调用 `createIndex`，再调用 `loadCollection` |
| `An incompatible index already exists` | 同一字段不支持原地替换索引，请先释放加载并调用 `dropIndex` 删除旧索引后重建 |
| 存在外部依赖阻止删除 | 请先清理引用该集合表或字段的外部视图/约束，再执行删除操作 |

---

## openGauss 运维扩展

以下扩展方法为 openGauss 运维场景提供，非原生 Milvus 标准接口：

### 刷新查询规划器统计

`analyzeCollection(String collectionName)` 对指定集合（或别名）执行数据库统计信息收集（`ANALYZE`）。在大批量导入数据或新建物理 ANN 索引后、首次加载检索前调用，有助于查询优化器选择更优检索计划。

### 稀疏向量容量扩容

- `upgradeSparseField(String collectionName, String fieldName)` / `upgradeSparseField(String collectionName, String fieldName, Path manifest, boolean isDryRun)`：预检（2 参或 `isDryRun=true`）并执行（`isDryRun=false` 且提供新清单路径）将历史稀疏向量字段扩容至最新坐标容量上限（`0..999,999,999`）并同步重建受管稀疏索引。
- 执行扩容前会以独占创建（`CREATE_NEW`）加 `fsync` 直接写入新清单文件，不覆盖已有路径；若事务明确回滚则自动清理新清单，若事务提交结果未知则保留清单并在异常消息中标明路径。预演模式不写入任何文件。
