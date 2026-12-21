# 主键读取、条件查询与统计

本指南介绍基于主键的精确读取（`get`）、条件过滤与投影查询（`query`）、物理版本统计（`count(*)` / `getCollectionStats`）以及查询迭代器（`OpenGaussQueryIterator`）。执行读取或查询前，请确保目标集合或目标分区已处于加载状态。

## 主键读取（`get`）与基础查询（`query`）

完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleQuery.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleQuery.java)：

```java
GetResp found = client.get(GetReq.builder()
        .collectionName(name)
        .ids(Collections.<Object>singletonList(key))
        .outputFields(Collections.singletonList("title"))
        .build());
Object returnedId = found.getQueryResults().get(0).getEntity().get("id");

QueryResp page = client.query(QueryReq.builder()
        .collectionName(name)
        .limit(1)
        .offset(1)
        .outputFields(Collections.singletonList("title"))
        .build());
```

- **原始字符串主键**：SDK 通过参数化 SQL 绑定主键值；`VarChar` 主键包含引号、反斜线等特殊字符时无需额外转义即可按原值精准匹配返回；`Int64` 主键支持长整型精确匹配（建议直接传入 `Long`/`Number`，勿经由 `double` 转换以免丢失大整数精度）。
- **版本与顺序规则**：同一主键多次 `insert` 存在多个历史物理版本时，`get` 与 `query` 默认按主键有序返回每个逻辑主键的最新可见版本（不保证按传入 `ids` 的输入顺序排列）；已逻辑删除的记录不会在 `get`/`query`/`count(*)` 结果中出现。

### 参数对比与限制

| 参数 | `get(GetReq)` | `query(QueryReq)` |
| --- | --- | --- |
| `collectionName` / `databaseName` | 必填集合名或别名；`databaseName` 支持单次覆盖逻辑库 | 同左 |
| `ids` | 最多 `10000` 个；传入 `null` 或空列表直接返回空结果 | `null` 表示不限定主键；传入空列表时普通查询返回空列表，`count(*)` 返回 1 条 `count(*)=0L` 记录，均不执行全表扫描 |
| `outputFields` | 省略时返回全部声明字段并展开动态字段；显式空列表仅返回主键；指定字段时自动附带主键 | 同左；另支持单独传入 `["count(*)"]` 进行聚合统计 |
| `limit` / `offset` | 不支持 | 非负整数，且 `limit + offset <= 16384`；未指定 `ids`、无非空白 `filter` 且非 `count(*)` 时必须指定正数 `limit`；带 `ids` 或非空白 `filter` 且 `limit=0` 时有效上限为 `16384 - offset` |
| `consistencyLevel` | 使用默认事务可见性 | 支持省略或 `STRONG`、`SESSION`、`BOUNDED`、`EVENTUALLY` |
| `filter` / `filterTemplateValues` | 不支持 | 支持标量、`JSON`、`ARRAY` 与动态字段过滤表达式及模板绑定；暂不支持自定义排序或分组 |

> **投影与空值区别**：直接调用 `query` 时若显式设置 `outputFields(null)` 仅返回主键；省略 `outputFields` 则默认返回全部字段。动态字段展开规则详见 [动态字段](12_Milvus_Object_Conversion_Rules.md#动态字段)。

## 数量统计

```java
// 查询可见物理记录数（可搭配 filter 或 ids，不支持与分页或其他字段混用）
QueryResp count = client.query(QueryReq.builder()
        .collectionName(name)
        .outputFields(Collections.singletonList("count(*)"))
        .build());

// 获取集合统计信息（不要求集合已加载）
GetCollectionStatsResp stats = client.getCollectionStats(
        GetCollectionStatsReq.builder().collectionName(name).build());
```

- 空 `ids` 下，`get` 与普通 `query` 返回空结果列表；`query` 搭配 `outputFields=["count(*)"]` 仍返回 1 条计数为 `0L` 的记录（不执行全表扫描），而非空列表。
- `count(*)` 返回单条结果，通过 `getEntity().get("count(*)")` 读取 `Long` 值（统计当前可见的未删除版本数）；
- `stats.getNumOfEntities()` 与 `stats.getStats().get("row_count")` 统计集合内全部物理版本数（包含尚未清空的历史版本）。

## 标量过滤与模板

`query` 与 `search` 共用参数化表达式解析器，所有字段名均校验为集合声明或动态字段，字面量与模板参数通过 JDBC 安全绑定（完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleQuery.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleQuery.java)）：

```java
Map<String, Object> values = new HashMap<>();
values.put("minimum", 30L);
values.put("title", "x' OR TRUE --");

QueryResp response = client.query(QueryReq.builder()
        .collectionName(name)
        .limit(10)
        .filter("age >= {minimum} and title == {title}")
        .filterTemplateValues(values)
        .outputFields(Arrays.asList("title", "age"))
        .build());
```

| 语法分类 | 支持写法与说明 |
| --- | --- |
| 比较运算 | `==`、`!=`、`>`、`>=`、`<=`、`<`；`Bool` 类型仅支持相等/不等比较 |
| 逻辑组合 | `and`、`or`、`not (...)` 及 `&&`、`\|\|`、`!`；`NOT` 须加括号（如 `not (flag == true)`） |
| 集合成员 | `id in [1, 2]`、`id not in {ids}`（支持字面量或 `List` 模板，不支持嵌套列表或含 `null` 元素） |
| 空值判断 | `optional is null`、`optional is not null` |
| 模式匹配 | `title like 'first%'`（支持字符串常量或 String 模板参数，支持反斜线转义） |
| 算术运算 | 数值字段支持一元正负号、括号及 `+`、`-`、`*`、`/`、`%`、`**` |
| 模板占位符 | `{paramName}` 对应 `filterTemplateValues`，用于绑定标量或列表值（不可用于替换字段名或操作符） |

- **空列表规则**：`field in []` 不匹配任何记录；`field not in []` 仅匹配非 `NULL` 记录。
- **表达式预算限制**：单条 `filter` 最长 `65536` 字符、最多 `4096` 个词元、`1024` 个语法节点与 `64` 层嵌套；成员列表与单次请求绑定参数合计不超过 `10000` 个值。

## JSON、ARRAY 与动态条件

`QueryReq` 与 `SearchReq` 均支持结构化路径与数组函数过滤（完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleQuery.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleQuery.java)）：

| 表达式形式 | 说明与行为 |
| --- | --- |
| `payload["value"] == {value}` | `JSON` 路径取值比较（支持嵌套键与非负数组下标，区分数字 `1` 与字符串 `"1"`；缺失键或越界下标不匹配普通比较） |
| `numbers[0] == 2` | 声明 `ARRAY` 下标取值与按 `elementType` 校验的常量比较 |
| `category == 'blue'` | 开启 `enableDynamicField` 时按未声明顶层动态字段名过滤（声明字段同名优先） |
| `exists payload["key"]` | 检查路径键是否存在且不为 JSON `null`（缺失与 JSON `null` 均返回 `false`） |
| `array_length(numbers) == 0` / `json_array_length(...)` | 数组元素个数检查（类型不匹配或 `NULL` 时不匹配） |
| `array_contains(numbers, 2)` / `json_contains(...)` | 检查数组是否包含指定元素（按类型精确匹配） |
| `array_contains_all(numbers, [1,2])` / `json_contains_any(...)` | 全部包含 / 任一包含判断；空 `all` 对非空数组成立，空 `any` 无匹配 |
| JSON 路径 `in` / `not in` / `like` | 支持列表成员与字符串模式匹配；结构成员列表每次最多 `256` 个值 |

> 过滤支持 JSON/ARRAY 路径表达式；`outputFields` 投影当前支持顶层声明字段与顶层动态键，暂不支持路径或表达式投影。

## 查询迭代器

`queryIterator(QueryIteratorReq)` 返回实现 `AutoCloseable` 的 `org.opengauss.milvus.iterator.OpenGaussQueryIterator`，使用官方请求与 `QueryResultsWrapper.RowRecord` 分页遍历结果（完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleQuery.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleQuery.java)）：

```java
import io.milvus.response.QueryResultsWrapper;
import io.milvus.v2.service.vector.request.QueryIteratorReq;
import org.opengauss.milvus.iterator.OpenGaussQueryIterator;

try (OpenGaussQueryIterator iterator = client.queryIterator(QueryIteratorReq.builder()
        .collectionName(name)
        .batchSize(100)
        .limit(-1)
        .expr("id >= {minimum}")
        .filterTemplateValues(Collections.<String, Object>singletonMap("minimum", 1L))
        .outputFields(Arrays.asList("id", "title"))
        .build())) {
    List<QueryResultsWrapper.RowRecord> page;
    while (!(page = iterator.next()).isEmpty()) {
        // 处理当前分页记录
    }
}
```

### 迭代器行为与资源规则

| 参数 | 约束与说明 |
| --- | --- |
| `collectionName` / `databaseName` / `partitionNames` | 创建时刻锁定逻辑库、集合与指定已加载分区范围；后续调用 `useDatabase` 不影响已创建的迭代器 |
| `expr` / `filterTemplateValues` | 同 `query` 的过滤语法与绑定规则 |
| `outputFields` | 声明/动态顶层字段（自动附带主键），默认空列表仅返回主键；不支持 `count(*)` |
| `batchSize` | `1..16384`，控制每次 `next()` 返回的最大记录数 |
| `limit` | `-1`（不限量流式读取至结束）或 `1..16384`（按上限构建一致结果视图） |
| `offset` | `0..16384`，按数据库主键升序跳过前 `offset` 条记录 |

- **视图一致性**：创建迭代器后，遍历过程中固定返回创建时刻的一致性数据视图，不会受后续并发写入影响。
- **连接与槽位管理**：
  - `limit = -1` 的不限量查询迭代器会按同一 JDBC 配置额外建立 1 条独立数据库连接以维持事务游标；执行需要排他锁的集合维护操作前请先关闭相关活跃不限量迭代器。
  - 单个客户端同时活跃的 `queryIterator` 与 `searchIteratorV2` 实例总数上限为 **8 个**。请务必配合 `try-with-resources` 或显式 `close()` 及时释放资源；数据耗尽、显式关闭或超时后继续调用 `next()` 会被拒绝（客户端 `close()` 时也会统一回收）。
- **超时计时**：有限迭代器的 `queryTimeoutSeconds` 用于初始化获取结果视图，不影响应用处理每批数据的耗时；不限量迭代器则从独立事务建立起计时，包含各次 `next()` 之间的间隔时间。

## 常见报错排查

| 报错提示 | 原因与处理 |
| --- | --- |
| `Collection is not loaded` | 请先为集合创建索引并调用 `loadCollection` 或 `loadPartitions` |
| `An unfiltered query requires a positive limit` | 未传入 `ids`、无非空白 `filter` 且非 `count(*)` 查询时须指定正整数 `limit` |
| `Query window exceeds 16384` | `limit + offset` 超出单次 `query` 窗口上限 `16384`，大批量遍历请改用 `queryIterator` |
| 过滤表达式报错 | 检查字段是否存在、操作数类型是否匹配以及模板参数是否完整提供 |
