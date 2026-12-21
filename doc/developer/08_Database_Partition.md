# 逻辑数据库与分区

本指南介绍多租户/多环境隔离所需的逻辑数据库管理（`Database`）、请求级逻辑库覆盖以及单集合内的显式分区与部分加载（`Partition`）。

## 逻辑数据库管理

逻辑数据库在 openGauss 中映射为 SDK 管理的独立 SQL Schema，物理数据库仍由客户端初始 JDBC URL 决定；切换逻辑库通过 Schema 路由完成，不改变初始 JDBC 物理库。初始连接默认逻辑库为 `default`（对应连接配置指定的初始 Schema）。

完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleDatabasePartition.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleDatabasePartition.java)：

```java
client.createDatabase(CreateDatabaseReq.builder().databaseName("tenant_a").build());
client.useDatabase("tenant_a");
String current = client.currentUsedDatabase();

DescribeDatabaseResp info = client.describeDatabase(
        DescribeDatabaseReq.builder().databaseName("tenant_a").build());
ListDatabasesResp databases = client.listDatabases();
```

> 官方 `3.0.12` 中 `useDatabase` 声明了 `InterruptedException`，应用调用时请按需捕获或在外层处理中断状态。

| 方法 | 行为与约束 |
| --- | --- |
| `createDatabase(CreateDatabaseReq)` | 创建受管逻辑库及对应 SQL Schema；命名规则与普通逻辑名相同，拒绝重名或保留名 `default`；`properties` 须为空 |
| `listDatabases()` | 返回当前客户端初始环境登记的全部逻辑库（含 `default`），不列出外部普通 SQL Schema |
| `describeDatabase(DescribeDatabaseReq)` | 校验逻辑库归属并返回名称信息 |
| `useDatabase(String)` | 校验目标库存在并更新客户端当前默认逻辑库选择；目标非法或等待中断时保留原选择 |
| `currentUsedDatabase()` | 返回客户端当前默认逻辑库名（初始为 `default`） |
| `dropDatabase(DropDatabaseReq)` | 仅允许删除不含任何集合且无外部依赖的非 `default` 空库（存在集合时须先逐一 `dropCollection`） |

### 请求级指定 `databaseName`

所有集合、索引、分区与数据操作请求均支持填写 `databaseName` 进行单次路由覆盖（省略、空值使用当前 `currentUsedDatabase()`，显式传入 `"default"` 访问初始默认库）。请求级覆盖不会改变客户端自身的默认选择：

```java
QueryResp result = client.query(QueryReq.builder()
        .databaseName("tenant_b")
        .collectionName("items")
        .ids(Collections.<Object>singletonList(1L))
        .outputFields(Collections.singletonList("title"))
        .build());
```

- **权限要求**：创建或删除逻辑库要求数据库账号具备在当前物理库下建/删 SQL Schema 的权限。如需切换物理数据库实例，请创建新的 `OpenGaussMilvusClient`。
- **与迭代器的交互**：`queryIterator` 与 `searchIteratorV2` 在创建时刻即锁定当时生效的逻辑库路由，后续调用 `useDatabase` 不影响已创建的迭代器实例。

---

## 显式分区与部分加载

每个集合默认永久保留 `_default` 分区，支持创建最多 `1024` 个显式命名分区（单次请求最多传入 `1024` 个分区名），并支持按分区粒度独立加载、释放与读取（完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleDatabasePartition.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleDatabasePartition.java)）：

```java
client.createPartition(CreatePartitionReq.builder()
        .collectionName("items").partitionName("archive").build());
client.loadPartitions(LoadPartitionsReq.builder()
        .collectionName("items").partitionNames(Collections.singletonList("archive")).build());

client.insert(InsertReq.builder()
        .collectionName("items").partitionName("archive").data(rows).build());

QueryResp selected = client.query(QueryReq.builder()
        .collectionName("items")
        .partitionNames(Collections.singletonList("archive"))
        .limit(10).build());

client.releasePartitions(ReleasePartitionsReq.builder()
        .collectionName("items").partitionNames(Collections.singletonList("archive")).build());
client.dropPartition(DropPartitionReq.builder()
        .collectionName("items").partitionName("archive").build());
```

### 分区管理规则

| 方法 | 说明与约束 |
| --- | --- |
| `createPartition` | 创建分区；重复创建幂等（不改变既有加载状态）；若集合其余部分当前已处于加载状态，新分区默认继承可读状态 |
| `dropPartition` | 物理清除该分区内全部历史数据并移除分区定义；不允许删除 `_default`，删除已加载分区前须先 `releasePartitions` |
| `hasPartition` / `listPartitions` | 判断分区是否存在，或返回集合全部当前分区名称列表（`List<String>`） |
| `loadPartitions` / `releasePartitions` | 精确控制目标分区的查询准入状态，不影响其他分区的加载状态 |
| `getPartitionStats` | 统计单个指定分区内的全部物理版本行数（不要求分区已加载） |

### 读写请求的分区路由范围

| 操作 | 分区生效规则 |
| --- | --- |
| `insert` / `upsert` | 省略或空 `partitionName` 写入 `_default` 分区；完整 `upsert` 仅失效目标分区内的同主键旧版本；`partialUpdate` 仅从目标分区读取合并且要求目标分区已加载 |
| `query` / `search` | 省略 `partitionNames` 时检索当前全部已加载分区；显式传入时要求每个目标分区均已存在且处于已加载状态 |
| `get` | 支持 `partitionName` 与 `partitionNames` 合并去重查询 |
| `delete` | 指定 `partitionName` 时仅在该分区内生效（若分区不存在会报错）；未指定时在全部分区生效，按 `ids`、直接主键条件或一般过滤条件删除均不要求分区已加载，命中后会逻辑删除对应主键在目标范围内的全部可见版本 |
| `truncateCollection` | 清空全部分区的数据，同时保留已有分区定义与各分区的加载状态 |

> 如需校验按分区查询的加载状态，可调用 `getLoadState(GetLoadStateReq)` 或 `getLoadStateV2(GetLoadStateReq)`。本 SDK 目前暂不支持 Partition Key 自动路由及分区名通配符匹配。
