# API 兼容范围与迁移说明

> **当前 PR1 阶段说明**：本批 PR 仅交付根目录 Maven 工程骨架与开发者文档，尚未迁入 `OpenGaussMilvusClient` 实现类。本文档列出本 SDK 规划并对齐的公开能力范围，将在 PR2（底座与资源管理）和 PR3（过滤、写入、检索、BM25、混合重排与迭代器）合入后逐步可用。

`org.opengauss.milvus.OpenGaussMilvusClient` 是本 SDK 规划的统一入口，直接复用官方 `io.milvus:milvus-sdk-java:3.0.12` 的请求/返回 DTO、枚举与向量类型，并将全部操作转换为 openGauss JDBC SQL 执行。客户端采用组合模式，不继承 `MilvusClientV2`，也不依赖原生 Milvus gRPC 服务。

## 迁移变更要点

| 原有 Milvus 代码 | openGauss SDK 适配方式 |
| --- | --- |
| 官方 SDK 依赖 | 引入 `org.opengauss:opengauss-milvus-sdk:0.1.0-SNAPSHOT`，沿用其传递的 `3.0.12` 官方 DTO |
| `MilvusClientV2` 与 `ConnectConfig` | 替换为 `OpenGaussMilvusClient`，通过 `JdbcConnectionConfig` 构造 |
| URI、Token 与传输层安全协议证书 | 改用 openGauss JDBC URL、数据库账号以及 `sslmode`/`sslrootcert` 等驱动属性 |
| 请求/返回对象与向量类 | 直接保留 `io.milvus.v2.service...`、`FloatVec`、`IndexParam` 等官方类型与 Builder |
| `dbName` 切换 | 通过 `useDatabase(name)` 切换默认逻辑库，或在单次请求中设置 `databaseName` |
| 资源释放 `close()` | 实现 `AutoCloseable`，推荐配合 `try-with-resources` 使用；关闭时释放本实例拥有的物理连接与活动游标 |
| 强依赖 `MilvusClientV2` 的上层库 | 需在调用侧定义抽象接口或做薄适配，无法将 `OpenGaussMilvusClient` 直接强转为 `MilvusClientV2` |

安装步骤请参考 [安装指南](01_Installation.md)，入门示例请参考 [快速开始](01_QuickStart.md)。

## 公开接口能力总览

| 功能域 | 支持的方法与返回 | 核心能力说明 | 详细指南 |
| --- | --- | --- | --- |
| 连接与版本 | `OpenGaussMilvusClient(JdbcConnectionConfig)`、`getServerVersion()`、`getServerVersionV2(GetServerVersionReq)`、`isClosed()`、`close()` | 支持 JDBC 连接池（默认 1..16）、显式 `rootSchema`、结构化脱敏诊断与断线恢复 | [连接管理](02_Client_Connection.md) |
| 集合与 Schema | `createSchema`、`createCollection`、`describeCollection`、`hasCollection`、`listCollections`、`dropCollection` | 支持完整 Schema（最多 4 个向量字段及索引）与双字段快速建集合 | [集合管理](03_Collection_Management.md) |
| 别名与重命名 | `createAlias`、`alterAlias`、`dropAlias`、`renameCollection`、`describeAlias`、`listAliases` | 支持同一逻辑库内的别名绑定、原子切换与集合重命名 | [集合别名](03_Collection_Management.md#集合别名与同库重命名) |
| 字段演进 | `addCollectionField`、`alterCollectionField`、`dropCollectionField` | 支持新增标量/JSON/ARRAY 字段、`VarChar` 扩长与无外部依赖字段删除 | [标量字段演进](03_Collection_Management.md#标量字段演进) |
| 逻辑库管理 | `createDatabase`、`dropDatabase`、`listDatabases`、`describeDatabase`、`useDatabase`、`currentUsedDatabase` | 映射为 openGauss 受管 SQL Schema；支持默认库切换与请求级路由覆盖 | [逻辑数据库与分区](08_Database_Partition.md) |
| 分区与部分加载 | `createPartition`、`dropPartition`、`loadPartitions`、`releasePartitions`、`hasPartition`、`listPartitions`、`getPartitionStats` | 保留 `_default` 分区，支持最多 1024 个显式分区及按分区加载/释放 | [显式分区与部分加载](08_Database_Partition.md#显式分区与部分加载) |
| 索引与加载状态 | `createIndex`、`dropIndex`、`loadCollection`、`refreshLoad`、`releaseCollection`、`flush`、`listIndexes`、`describeIndex`、`getLoadState`、`getLoadStateV2` | 支持精确检索（`FLAT`/`BIN_FLAT`/`SPARSE_EXACT`）、`HNSW`/`IVF` 与 `BM25` | [索引与加载状态](03_Collection_Management.md#索引与加载状态) |
| 实体读写 | `insert`、`upsert`、`delete`、`truncateCollection` | 支持 `COPY BINARY`（含空串）与分批多行参数化 `INSERT`、`Int64`/`VarChar` AutoID、完整/部分更新、未加载条件删除与清空 | [实体读写](04_Entity_CRUD.md) |
| 主键读取与查询 | `get`、`query`、`getCollectionStats` | 支持原始字符串主键绑定、标量/JSON/ARRAY/动态条件过滤、投影分页与 `count(*)` | [查询与搜索](05_Query_Search.md) |
| 向量与混合检索 | `search`、`hybridSearch` | 支持五类向量及 `BM25` 文本搜索、`RRF`/`Weighted` 融合、范围/分组/舍入与 `ef`/`nprobe` | [向量搜索](06_Vector_Search.md)、[混合检索](13_Hybrid_Search.md) |
| 迭代器 | `queryIterator(): OpenGaussQueryIterator`、`searchIteratorV2(): OpenGaussSearchIterator` | 实现 `AutoCloseable`；支持不限量与有限查询迭代，以及有限批量搜索迭代 | [查询迭代器](05_Query_Search.md#查询迭代器)、[搜索迭代器](06_Vector_Search.md#有限v2搜索迭代器) |
| 异步读取 | `getAsync`、`queryAsync`、`searchAsync`、`hybridSearchAsync` | 返回 `CompletableFuture`，复用主连接池并发执行（默认队列容量 32，可配） | [异步读取](02_Client_Connection.md#异步读取) |
| 维护扩展 | `analyzeCollection`、`upgradeSparseField` | openGauss 扩展维护接口，用于规划器统计刷新与历史稀疏向量列容量扩容 | [集合管理](03_Collection_Management.md#刷新查询规划器统计) |

> 完整接口签名、默认参数规则及返回属性说明请见 [公开接口与对象契约](14_API_Reference.md)。

## 参数与类型限制

- **命名规则**：集合、逻辑库、分区与别名名称为 1..255 个 ASCII 字母/数字/下划线且首字符非数字；新建集合与新增字段的全部字段名为 1..63 个 UTF-8 字节，须以 Unicode 字母开头（不含 `_`）、后续允许 Unicode 字母/数字/`_`，不含 NUL 字符，且不得命中 11 个不区分大小写的过滤保留字（`and`/`or`/`not`/`in`/`like`/`is`/`null`/`none`/`true`/`false`/`exists`），已存在历史集合字段的读取与维护不受影响；单集合最多 64 个字段（包含 1 个 `Int64`/`VarChar` 主键及 1..4 个向量字段）；`VarChar.maxLength` 为 1..65535 字节。
- **一致性级别**：接受 `STRONG`、`SESSION`、`BOUNDED`、`EVENTUALLY`，均基于 openGauss 数据库事务可见性实现。
- **数据类型与向量边界**：支持常规标量（含 `nullable` 与 `default`）、`JSON`、`ARRAY`、动态字段（`enableDynamicField`），以及 `FloatVector`、`Float16Vector`、`BFloat16Vector`、`BinaryVector`、`SparseFloatVector`（坐标 `0..999,999,999`、每向量最多 16,000 条目）与 `BM25` 生成字段。详细编解码规则见 [Milvus 对象转换规则](12_Milvus_Object_Conversion_Rules.md)。
- **暂不支持范围**：不提供 V1 客户端、RBAC 权限管理、分区键（Partition Key）、资源组、集群复制管理、跨逻辑库集合重命名、无界流式搜索（旧版 `searchIterator`）及异步写入接口。未支持请求字段若传入非默认值，SDK 将以 `INVALID_PARAMS` 拒绝。

## 使用差异说明

- **原始字符串主键**：SDK 在 `get`/`query` 中采用参数化 SQL 绑定主键，字符串主键包含引号或反斜线等特殊字符时可原样匹配返回。
- **标量字段演进**：新增字段支持“非空且带默认值”；为避免截断历史数据不支持缩短 `VarChar` 长度。
- **AutoID 部分更新**：`partialUpdate=true` 仅更新已存在的目标实体；目标主键不存在时将拒绝整批请求，如需写入新实体请使用完整 `upsert`。
- **迭代与加载语义**：`getLoadState` 反映集合及分区的实际可读取状态；`queryIterator` 按数据库主键顺序输出一致性视图；`searchIteratorV2` 要求显式指定 `limit`（1..16384）。
- **集合归属保护**：SDK 管理的集合由内部元数据绑定归属，不会误接管外部普通同名表；请统一通过 SDK 接口管理集合生命周期，避免手工修改或外部逻辑导入后直接覆盖同名物理表。
