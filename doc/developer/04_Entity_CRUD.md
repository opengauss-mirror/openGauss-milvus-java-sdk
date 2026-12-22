# 实体写入、更新与删除

本指南介绍集合数据的写入（`insert`）、条件与主键删除（`delete`）、集合清空（`truncateCollection`）及完整替换（`upsert`）。部分字段合并与 `ARRAY` 局部操作请参见 [JSON 与动态字段](10_JSON_Dynamic.md)。

## 插入数据（`insert`）

写入操作不要求集合处于已加载（loaded）状态（完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleCrud.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleCrud.java)）：

```java
long key = 9007199254740993L;
InsertResp result = client.insert(InsertReq.builder()
        .collectionName(name)
        .data(Arrays.asList(
                row1, // id = key
                row2, // id = key
                row3  // id = key + 1
        ))
        .build());
```

- **结果返回**：`result.getInsertCnt()` 为写入行数，`result.getPrimaryKeys()` 按输入行顺序返回全部主键（含重复键，不做去重），且不会修改调用方传入的原 `JsonObject` 对象。
- **重复主键语义**：`insert` 不会覆盖已有同主键实体，同一主键的多次写入在物理存储中保留独立版本；`get` 返回每个主键的最新有效版本，`query` 返回每个主键符合条件的最新有效版本，而 `getCollectionStats` 统计的是全部物理历史版本数。

### `InsertReq` 参数规范

| 参数 | 约束说明 |
| --- | --- |
| `collectionName` | 目标集合名称（或已绑定别名） |
| `databaseName` | 可选，单次覆盖逻辑库路由 |
| `data` | 非 `null` 的 `List<JsonObject>`，单批最多 `10000` 行；每行须提供全部必填非 AutoID 字段，空列表直接返回计数 `0` |
| `partitionName` | 可选，省略或空字符串默认写入 `_default` 分区；显式指定时目标分区必须已存在 |

### 自动主键（AutoID）

若集合主键设置了 `autoID(true)`，支持 `Int64` 与 `VarChar` 两种主键类型：
- **`Int64` AutoID**：写入时每行须省略主键字段，返回由序列生成的 `Long` 主键；
- **`VarChar` AutoID**：由集合独立序列（随 `dropCollection` 一并清理）自动生成主键。当 `maxLength >= 20` 时输出十进制字符串（如 `"1"`、`"2"`）；当 `maxLength < 20` 时使用小写 base36（`0-9a-z`，从 `"0"` 起）扩大唯一空间，空间耗尽时返回 `INVALID_PARAMS`。同时兼容整批显式传入主键（原样保留、不对表内已有数据查重），但同一批次内不允许混用显式主键与省略主键。

```java
InsertResp result = client.insert(InsertReq.builder()
        .collectionName(name)
        .data(Collections.singletonList(rowWithoutId))
        .build());
Object generatedKey = result.getPrimaryKeys().get(0);
```

> AutoID 由数据库序列生成，不保证跨批或发生回滚后序号连续。

### 字段输入规范

| 数据类型 | 输入与转换说明 |
| --- | --- |
| `Int8` / `Int16` / `Int32` | 按声明整型范围校验后写入，读取时返回 `Integer` |
| `Int64` | 校验 `Long` 精确范围，读写全程保持 `Long` 精度（避免 `double` 精度丢失） |
| `Bool` | 按布尔类型转换，读取时返回 `Boolean` |
| `Float` / `Double` | 拒绝 `NaN`/`Infinity` 非有限值，读取返回对应浮点包装类型 |
| `VarChar` | 按 UTF-8 字节长度校验不得超过 `maxLength`，读取返回 `String` |
| `FloatVector` | 长度须等于声明 `dimension` 且所有分量有限；传入 JSON 数组，读取返回 `List<Float>` |
| `Float16Vector` / `BFloat16Vector` | 传入长度为 `dimension * 2` 的小端字节 JSON 数组，读取返回 `ByteBuffer` |
| `BinaryVector` | 传入长度为 `dimension / 8` 的字节 JSON 数组，读取返回 `ByteBuffer` |
| `SparseFloatVector` | 传入 0 基索引与有限权重构成的 JSON 对象，读取返回 `SortedMap<Long, Float>` |

> 整批数据会在正式写库前统一校验编码与维度，任意一行非法（包括 `nullable`/`default` 或长度越界）都会导致整批拒绝并回滚，不写入部分数据；提交结果若因网络中断报 `unknown`，请使用独立查询核对实际数据后再决定重传。

## 批量写入传输

创建客户端时可通过 `WriteOptions` 控制大批量写入传输策略，默认配置为：

`new WriteOptions("auto", 512, 8 * 1024 * 1024, 256L * 1024 * 1024, 100)`

- **模式选择（`auto` / `off`）**：当启用 `auto` 且批量行数达到阈值（默认 `>= 512` 行）、帧大小在上限以内，且具备临时表/权限条件时，SDK 会在同一事务内使用 `COPY BINARY` 二进制流高效导入（在 openGauss A/PG 双模式下均完整保留空字符串 `""`）；小批量写入或配置 `"off"` 时，自动走分批多行参数化 `INSERT`（每批行数取 `min(500, floor(32767 / 列数))`，通过 `ordinal + ORDER BY` 与 `"_og_row_id"` 排序严格保持输入行序返回主键）。
- **填充因子（`fillfactor`）**：最后一位参数（取值 `50..100`）用于新创建集合底层存储表的页面预留空间比例设置，已建集合保持原有设置不变。

## 删除数据（`delete`）与清空集合（`truncateCollection`）

### 删除（`delete`）

支持按主键列表或条件表达式删除实体（完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleCrud.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleCrud.java)）：

```java
// 按主键列表删除
DeleteResp byIds = client.delete(DeleteReq.builder()
        .collectionName(name)
        .ids(Arrays.<Object>asList(1L, 1L, 99L))
        .build());

// 按过滤表达式及模板删除
DeleteResp byFilter = client.delete(DeleteReq.builder()
        .collectionName(name)
        .filter("title == {title}")
        .filterTemplateValues(Collections.<String, Object>singletonMap("title", "second"))
        .build());
```

| 参数 | 规则说明 |
| --- | --- |
| `ids` / `filter` | 二者必须且只能指定其一；`ids` 单批最多 `10000` 个，空 `ids` 或空白 `filter` 会被拒绝 |
| `filterTemplateValues` | 与 `filter` 配合使用，语法与类型约束同 [查询过滤](05_Query_Search.md#标量过滤与模板) |
| `partitionName` | 可选，仅限定单个目标分区范围；未指定时在全集合生效 |
| `databaseName` / `consistencyLevel` | 支持逻辑库路由覆盖及一致性枚举 |

- **执行与计数规则**：按 `ids`、直接主键条件或一般过滤条件删除均**不要求集合先加载**（若显式指定了不存在的分区，仍会明确报错 `partition not found`）。按 `ids` 或直接主键条件删除返回 `deleteCnt` 为去重后的提交主键数；按一般条件删除返回匹配到的不同可见主键数。
- **逻辑删除语义**：删除会在同一事务内将目标主键下的所有历史可见版本标记为逻辑删除；此后 `get`、`query`、`count(*)` 与 `search` 均不再返回这些记录，但可重新插入同主键的新版本；`getCollectionStats` 仍包含已删除的历史物理版本。

### 清空集合（`truncateCollection`）

```java
client.truncateCollection(TruncateCollectionReq.builder()
        .collectionName(name)
        .build());
```

清空集合内的全部可见及历史逻辑删除记录，同时**保留集合 ID、Schema、索引定义、加载状态与 AutoID 当前序列值**。

## 完整实体替换（`upsert`）

`upsert`（默认 `partialUpdate=false`）用于按主键整体插入新实体或覆盖已有实体（完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleCrud.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleCrud.java)）：

```java
UpsertResp result = client.upsert(UpsertReq.builder()
        .collectionName(name)
        .data(Arrays.asList(newEntity, replacement))
        .build());
```

- **覆盖与新建语义**：单批最多 `10000` 行，且**同一批次内不允许包含重复主键**（如需先后两次更新同一主键请分批调用）。对每条记录，SDK 会先将目标主键下已存在的旧版本逻辑删除，再写入完整新实体（目标主键不存在时按新实体插入）。未提供的可空或带默认值字段将重新按 Schema 规则填充；`JSON`、`ARRAY` 与动态字段均整体替换为新内容。
- **AutoID 集合的 `upsert`**：完整替换时每行仍需传入**原主键**以定位要失效的旧版本；写入时按官方 Milvus 语义自动生成新的 `Int64` 或 `VarChar` 主键并在 `result.getPrimaryKeys()` 返回，调用方需保存新生成的主键（即使传入的原主键不存在，也会写入并生成新主键）。部分更新（`partialUpdate=true`）则保留已有主键不变。
- **分区范围**：指定 `partitionName` 时仅写入目标分区并仅失效目标分区内的同主键旧版本，其他分区中的同主键记录不受影响。

## BM25语料的事务维护

对启用了 `BM25` 函数与文本索引的集合执行 `insert`、`upsert`、`delete`、`truncateCollection` 或 `dropPartition` 时：
- 写入时只需填写原始 `VarChar` 文本字段，`NULL` 文本不纳入索引语料，空字符串保留；
- SDK 会在源数据修改同一事务内同步重建最新有效语料对应的 BM25 文本索引，失败时连同源数据变更整体回滚。由于重建耗时随活语料规模增长，建议在批量更新文本数据时尽量合并批次写入，避免高频单条写删。

## 常见写入问题

| 报错 / 现象 | 原因与处理 |
| --- | --- |
| `Rows may only contain declared non-AutoID fields` | 检查是否传入了未开启 `enableDynamicField` 的多余字段，或为 `autoID=true` 的主键手动传了值 |
| `VarChar exceeds maxLength bytes` | 字符长度按 UTF-8 字节计算（如中文通常占 3 字节），请适当扩大字段 `maxLength` |
| `FloatVector dimension mismatch` | 核对每行向量长度是否与 Schema 声明的 `dimension` 完全一致 |
| 插入 2 条同主键记录但 `query` 只返回 1 条 | `insert` 允许同一主键多个版本并存，`get` 取最新有效版本，`query` 取符合条件的最新有效版本 |
