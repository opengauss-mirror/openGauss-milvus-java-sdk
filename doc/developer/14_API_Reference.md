# 公开接口与对象契约

> **当前 PR1 阶段说明**：本批 PR 仅交付根目录 Maven 工程骨架与开发者文档，`OpenGaussMilvusClient` 公开方法将在 PR2～PR3 依次迁入。

本 SDK 规划的适配入口为 `org.opengauss.milvus.OpenGaussMilvusClient`，复用官方 `io.milvus:milvus-sdk-java:3.0.12` 的请求/返回 DTO、枚举与向量类型，全部能力通过 openGauss JDBC 执行。

本文档列出所有公开方法、参数默认值边界及返回字段约定。内部辅助子包中的类仅作模块内部使用，不作为稳定扩展 API。

## 公开接口清单

除下表特殊说明外，各公开方法参数及泛型返回类型与官方 `3.0.12` `MilvusClientV2` 保持一致。

| 功能域 | 公开方法 | 说明与差异摘要 | 参考指南与示例 |
| --- | --- | --- | --- |
| 连接与生命周期 | `OpenGaussMilvusClient(JdbcConnectionConfig)`、`getServerVersion`、`getServerVersionV2`、`isClosed`、`close` | `getServerVersion` 返回 JDBC 元数据版本，`V2` 返回 SQL `version()` | [02_Client_Connection](02_Client_Connection.md)、`ExampleBasic` |
| 集合管理 | `createSchema`、`createCollection`、`describeCollection`、`hasCollection`、`listCollections`、`dropCollection` | `listCollections` 无参数；`describeCollection` 仅按 `collectionName` 查询 | [03_Collection_Management](03_Collection_Management.md)、`ExampleCollection` |
| 字段演进 | `addCollectionField`、`alterCollectionField`、`dropCollectionField` | 支持新增标量/`JSON`/`ARRAY`、`VarChar` 扩长、无外部依赖字段删除 | [03_Collection_Management](03_Collection_Management.md#标量字段演进)、`ExampleCollection` |
| 别名与重命名 | `createAlias`、`alterAlias`、`dropAlias`、`listAliases`、`describeAlias`、`renameCollection` | `ListAliasResp` 列表属性为 `alias`；仅支持同逻辑库内重命名 | [03_Collection_Management](03_Collection_Management.md#集合别名与同库重命名)、`ExampleCollection` |
| 分区管理 | `createPartition`、`dropPartition`、`hasPartition`、`listPartitions`、`getPartitionStats`、`loadPartitions`、`releasePartitions` | `listPartitions` 返回 `List<String>`；支持显式命名分区（保留 `_default`） | [08_Database_Partition](08_Database_Partition.md#显式分区与部分加载)、`ExampleDatabasePartition` |
| 索引管理 | `createIndex`、`listIndexes`、`describeIndex`、`dropIndex` | `listIndexes` 返回 `List<String>`；支持 `FLAT`/`BIN_FLAT`/`SPARSE_EXACT`、`HNSW`/`IVF` 与 `BM25` | [06_Vector_Search](06_Vector_Search.md#物理hnsw与ivf索引)、`ExampleCollection`、`ExampleHybrid` |
| 加载与状态 | `loadCollection`、`refreshLoad`、`getLoadState`、`getLoadStateV2`、`releaseCollection`、`flush` | `getLoadState` 返回 `Boolean`，`V2` 返回 `LoadState` 枚举；`flush` 校验已提交访问 | [03_Collection_Management](03_Collection_Management.md#索引与加载状态)、`ExampleCollection` |
| 数据写入与变更 | `insert`、`upsert`、`delete`、`truncateCollection` | 对应官方 Req/Resp；支持完整替换与 `partialUpdate` 部分更新 | [04_Entity_CRUD](04_Entity_CRUD.md)、[10_JSON_Dynamic](10_JSON_Dynamic.md)、`ExampleCrud` |
| 查询与统计 | `get`、`query`、`getCollectionStats` | 原始主键绑定、投影分页、`count(*)` 与实体统计 | [05_Query_Search](05_Query_Search.md)、`ExampleQuery` |
| 向量与混合检索 | `search`、`hybridSearch` | 返回官方 `SearchResp`；混合检索支持 `RRF` 与 `Weighted` 排序 | [06_Vector_Search](06_Vector_Search.md)、[13_Hybrid_Search](13_Hybrid_Search.md)、`ExampleSearch` / `ExampleHybrid` |
| 查询迭代器 | `queryIterator` | 接受 `QueryIteratorReq`，返回 `OpenGaussQueryIterator` | [05_Query_Search](05_Query_Search.md#查询迭代器)、`ExampleQuery` |
| 搜索迭代器 | `searchIteratorV2` | 接受 `SearchIteratorReqV2`，返回 `OpenGaussSearchIterator` | [06_Vector_Search](06_Vector_Search.md#有限v2搜索迭代器)、`ExampleSearch` |
| 逻辑数据库 | `createDatabase`、`dropDatabase`、`listDatabases`、`describeDatabase`、`useDatabase`、`currentUsedDatabase` | `useDatabase(String)` 保留 `InterruptedException` 声明 | [08_Database_Partition](08_Database_Partition.md)、`ExampleDatabasePartition` |
| 异步读取 | `getAsync`、`queryAsync`、`searchAsync`、`hybridSearchAsync` | 返回 `CompletableFuture`，复用主连接池并发执行（默认队列容量 32，可配置） | [02_Client_Connection](02_Client_Connection.md#异步读取)、`ExampleHybrid` |
| 维护扩展 | `analyzeCollection`、`upgradeSparseField` | openGauss 扩展接口：统计刷新与历史稀疏向量容量扩容 | [03_Collection_Management](03_Collection_Management.md#刷新查询规划器统计) |

## 参数与默认值规则

- 所有 SQL 值均采用 JDBC 参数化绑定，过滤表达式与 `searchParams` 均通过校验后编译执行。
- 每次请求中的 `databaseName` 可单次覆盖当前逻辑库路由，省略或为空时使用 `currentUsedDatabase()`。

| 参数位置 | 约定规则 |
| --- | --- |
| 未支持的官方 DTO 字段 | 须保持 `3.0.12` Builder 默认值；传入非默认值将以 `INVALID_PARAMS` 拒绝 |
| `DescribeCollectionReq.collectionId` | 暂不支持，须保持 `null`，仅按 `collectionName` 描述 |
| `DropCollectionReq` / `ReleaseCollectionReq` | `async`/`timeout` 保持官方默认 `true`/`60000`，操作在 SQL 事务提交后返回 |
| `loadCollection` / `loadPartitions` | 支持 `refresh(true)` 核验加载状态与索引；其余高级字段保持默认值 |
| `get` / `query` 的 `ids` | 支持原始 `Int64`/`VarChar` 主键绑定；空 `ids` 不执行全表扫描：`get` 与普通 `query` 返回空结果列表；`query` 配合 `outputFields=["count(*)"]` 返回 1 条 `count(*)=0L` 记录，详见 [查询与统计](05_Query_Search.md#数量统计) |
| `search.topK` 与 `limit` | `limit` 必须为正数；`topK` 可为 `0`，否则须与 `limit` 一致，详见 [搜索参数](06_Vector_Search.md#searchreq-参数规范) |
| `hybridSearch` | 每路须显式指定 `vectorFieldName` 与相同 query 数量；`WeightedRanker` 默认 `norm_score=false` |
| `consistencyLevel` | 接受 `STRONG`、`SESSION`、`BOUNDED`、`EVENTUALLY`，均按 SQL 事务可见性执行 |
| 请求对象所有权 | 同步执行期间勿并发修改入参对象；异步提交时仅冻结当前逻辑库路由快照，正常完成前调用方须保持请求对象及其嵌套可变参数不变；`CompletableFuture.cancel` 会立即结束 Future 状态，但不保证终止排队或执行中的后台 JDBC/SQL 任务，取消后仍须保持这些参数不变直至后台任务实际结束（建议不要复用已提交的可变请求对象），详见 [异步读取](02_Client_Connection.md#异步读取) |

## 返回对象属性说明

| 返回类型 | 实际填充字段 | 使用注意事项 |
| --- | --- | --- |
| `DescribeCollectionResp` | 集合与逻辑库名、别名、描述、持久 `collectionID`、字段与向量列表、主键名、动态/AutoID 标记、Schema、一致性、分区数与 `schemaVersion` | 原生分片（shard/channel）或创建时间等扩展属性保持默认值 |
| `CollectionSchema` | 声明类型、字段 ID、维数、`nullable`/`default`、动态开关与 BM25 函数关系 | 字段 ID 为逻辑稳定标识；BM25 生成输出不暴露词表权重 |
| `InsertResp` / `UpsertResp` | 本次写入/替换计数及按输入顺序排列的主键列表（AutoID 返回生成主键） | 计数为本次操作行数，不等同于全局去重后可见实体总数 |
| `DeleteResp` | `deleteCnt`（去重提交键数或匹配主键数）；`primaryKeys` 为空列表 | 不返回服务端时间戳 |
| `GetResp` / `QueryResp` | `queryResults` 中按声明类型解码的 `entity` | 普通读取自动包含主键字段并按主键有序；`count(*)` 聚合仅返回 1 条含 `Long` 计数的记录 |
| `SearchResp.SearchResult` | 每条 query 一组，含 `id`、`primaryKey`、`Float score` 与请求的 `entity`（空组保留） | `score` 方向取决于距离指标或融合配置 |
| `DescribeIndexResp.IndexDesc` | 逻辑索引名、字段名、索引类型、指标、归一化参数、`Finished` 状态及扩展执行方式标记 | 进度计数属性（`indexedRows`/`totalRows`）保持 `0` |
| 统计响应 | `numOfEntities` 与 `stats.row_count` | 统计包含历史物理版本，可能大于 `get`/`query` 可见实体数 |
| `ListAliasResp` / `DescribeAliasResp` | `dbName`/`databaseName`、`collectionName`、`alias` | 仅限同一逻辑库内绑定 |
| 数据库响应 | 受管理逻辑库名称列表或单个库描述；`properties` 为空 | 仅列出本 SDK 创建与管理的逻辑库 |
| `OpenGaussMilvusException` | 暴露 `getStage()`、`getSqlState()`、`getCommitOutcome()`、`isConnectionLost()`、`isTimedOut()`、`getDiagnostic()` 与 `isRetryable()`（恒为 `false`），全程脱敏 | 异常诊断见 [02_Client_Connection](02_Client_Connection.md#错误处理与异常恢复) |

## 请求执行流程

```mermaid
flowchart LR
  A[官方请求 DTO] --> B[OpenGaussMilvusClient]
  B --> C[冻结逻辑库路由并开启事务]
  C --> D[加载集合元数据与索引定义]
  D --> E[参数校验与 JDBC 绑定执行]
  E --> F[结果解码与 DTO 组装]
  F --> G[单事务提交返回 / 提交前执行异常回滚该事务]
```

上图描述单事务操作。带 `indexParams` 的 `createCollection` 会先提交基础集合，再创建索引；索引阶段失败不会回滚已提交的基础集合，可按 [集合管理恢复步骤](03_Collection_Management.md#多向量字段和独立索引) 补建索引并加载。提交结果不确定的处理见 [异常恢复](02_Client_Connection.md#错误处理与异常恢复)。

需要集合元数据的操作在事务内直接获取最新集合元数据，不在进程内缓存过时 Schema 状态，确保多客户端共享同一数据库 Schema 时的结构一致性。
