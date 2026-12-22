# 客户端连接管理

使用 `JdbcConnectionConfig` 创建 `OpenGaussMilvusClient`。客户端默认维护 1..16 条主池物理连接（可通过 `maxConnections` 调整，设为 1 即串行模式），游标与 `ANALYZE` 使用独立二级连接，单事务操作在独立事务内原子提交或回滚；带 `indexParams` 的 `createCollection` 分阶段提交，详见下文事务边界。

## 通过连接配置创建

下例复用 [快速开始](01_QuickStart.md#完整接入示例) 的 `requiredEnv(String)` 辅助方法，先校验三个必需环境变量，再构造配置；缺失或空白时异常仅报告变量名，不包含变量值。

```java
import org.opengauss.milvus.JdbcConnectionConfig;
import org.opengauss.milvus.OpenGaussMilvusClient;

JdbcConnectionConfig config = JdbcConnectionConfig.builder()
        .url(requiredEnv("OPENGAUSS_JDBC_URL"))
        .user(requiredEnv("OPENGAUSS_USER"))
        .password(requiredEnv("OPENGAUSS_PASSWORD").toCharArray())
        .connectTimeoutSeconds(10)
        .queryTimeoutSeconds(30)
        .build();

try (OpenGaussMilvusClient client = new OpenGaussMilvusClient(config)) {
    System.out.println(client.getServerVersion());
}
```

### `JdbcConnectionConfig` 配置项

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `url(String)` | **必填** | openGauss JDBC SQL 地址（`jdbc:opengauss://host:port/database`）；不允许在 URL 中内嵌用户凭据或查询参数 |
| `user(String)` | 未设置 | 数据库用户名 |
| `password(char[])` | 空字符数组 | 数据库密码；不会输出到异常或 `toString()` 日志 |
| `connectTimeoutSeconds(int)` | `10` | 建连超时时间（正整数秒） |
| `queryTimeoutSeconds(int)` | `30` | 单次请求执行超时上限（正整数秒），覆盖查询等待与 SQL 执行阶段 |
| `writeOptions(WriteOptions)` | `auto`、512 行、8 MiB 缓冲、256 MiB 帧上限、fillfactor 100 | 控制大批量写入的 `COPY BINARY` 阈值与新表填充因子，详见 [批量写入传输](04_Entity_CRUD.md#批量写入传输) |
| `maxConnections(int)` | `16` | 主连接池最大连接数（正整数，`1` 表示主池串行模式） |
| `asyncQueueCapacity(int)` | `32` | 异步读取有界等待队列容量（正整数） |
| `rootSchema(String)` | 未设置 | 可选显式根逻辑库 SQL Schema 名称（省略时由数据库解析 `currentSchema` 或 `options` 中显式指定的 `search_path`，取 current_schema()，未配置路径则使用 milvus，只读账号建议显式指定） |
| `driverProperty(name, value)` | 无 | 传递标准驱动属性（如 `currentSchema`、`sslmode`、`sslrootcert`）；禁止通过该项覆盖 `user`、密码或超时字段 |

- **初始 Schema 与物理库**：`driverProperty("currentSchema", schema)` 用于指定物理库下的默认 Schema，不等同于 Milvus 逻辑库切换；如需访问不同的物理数据库，请创建新的客户端实例。
- **传输层安全协议 安全连接**：建议在生产环境中启用加密传输并校验主机身份，例如配置 `driverProperty("sslmode", "verify-full")` 与 `driverProperty("sslrootcert", rootCertificate)`。完整连接示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleBasic.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleBasic.java)。

SDK 使用固定 openGauss JDBC 驱动建立并拥有连接。标准 传输层安全协议 参数及普通驱动选项保持可用；自定义传输工厂、额外列加密、自动重放和多连接负载均衡选项不在支持范围内。

## 事务、超时与资源关闭

- **事务边界**：单事务操作在独立事务内执行 SQL 并组装返回结果，提交前的执行失败会回滚该事务。带 `indexParams` 的 `createCollection` 是分阶段提交的例外：基础集合提交后若索引阶段失败，基础集合仍会保留且未加载，需 [补建索引并加载](03_Collection_Management.md#多向量字段和独立索引)。提交结果不确定时应先核对实际状态，详见下文异常恢复。同一个客户端实例不跨多个公开调用维持长事务。
- **超时与版本查询**：单次调用共享 `queryTimeoutSeconds` 预算；若数据库服务端配置了更短的 `statement_timeout`，以服务端为准。`getServerVersion()` 返回 JDBC 元数据版本，`getServerVersionV2(GetServerVersionReq)` 返回数据库 `version()` 输出。
- **连接关闭**：`OpenGaussMilvusClient` 实现 `AutoCloseable`，可安全重复调用 `close()`。`close()` 先拒绝新请求及排队任务，等待真实在途 SQL 结束并关闭主连接与登记的迭代器资源；关闭后所有新请求（含空批操作）均会被拒绝。

## 错误处理与异常恢复

请求失败统一抛出 `OpenGaussMilvusException`（继承自官方 `MilvusClientException`）。参数校验失败通常返回 `INVALID_PARAMS`；数据库或连接异常会附带结构化且完全脱敏的诊断信息（主消息、诊断文本与原因链均不泄露密码、主机、端口、用户名或业务行数据）：

| 方法 | 说明 |
| --- | --- |
| `getStage()` | 故障发生的生命周期阶段：`connect`、`execute`、`commit`、`analyze` 或 `client` |
| `getSqlState()` | 返回数据库 5 位 `SQLSTATE`（如有，如认证失败 `28*`、查询取消 `57014`、锁不可用 `55P03`、断连 `08*`/`57P01`） |
| `getCommitOutcome()` | 提交状态：`not_started`（未开始写入）、`rolled_back`（已确认回滚）、`unknown`（网络异常等导致回执不确定）或 `committed`（维护动作已提交） |
| `isConnectionLost()` | 是否在已建连的执行、提交或 `ANALYZE` 阶段发生断连 |
| `isTimedOut()` | 是否因建连超时、执行超时或请求截止时间到期而失败 |
| `getDiagnostic()` | 脱敏分类诊断文本，清晰区分认证失败、建连超时、拒绝连接、执行超时、查询取消（`57014`）、锁不可用（`55P03`）与执行/提交/`ANALYZE` 中断连 |
| `isRetryable()` | 固定返回 `false`，SDK 不对写请求自动重放 |

| 失败状态 | 建议处理方式 |
| --- | --- |
| `not_started` | 检查参数或连接配置后修正调用，勿原地死循环重试 |
| `rolled_back` | 本次操作未生效，可按业务幂等规则安全重试 |
| `unknown` | 当前物理连接将被自动废弃并在下一次请求时尝试重连；请先通过独立查询核对实际数据后再决定补偿或重试 |
| 异步 `Future` 已取消 | 取消 Future 不代表后台 SQL 已停止；SQL 仍按自身期限执行 |

异常与错误码演示见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleBasic.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleBasic.java)。

## 迭代器与混合检索的连接使用

- **查询与搜索迭代器**：不限量 `queryIterator` 会按同一 JDBC 配置额外建立 1 条独立连接；有限 `queryIterator` 与 `searchIteratorV2` 在创建结果视图后不长期占用额外数据库连接。所有活跃迭代器共用客户端最多 8 个登记槽，请务必通过 `try-with-resources` 显式关闭，详见 [查询迭代器](05_Query_Search.md#查询迭代器) 与 [搜索迭代器](06_Vector_Search.md#有限v2搜索迭代器)。
- **混合检索**：`hybridSearch` 在单次连接事务内同步执行全部召回与融合，详见 [混合检索](13_Hybrid_Search.md)。

## 异步读取

同一个 `OpenGaussMilvusClient` 直接提供以下四个异步读取方法，返回 `CompletableFuture`，无需额外创建专用异步客户端：

| 方法 | 返回类型 | 说明 |
| --- | --- | --- |
| `getAsync(GetReq)` | `CompletableFuture<GetResp>` | 与同步 `get` 相同的主键读取与投影规则 |
| `queryAsync(QueryReq)` | `CompletableFuture<QueryResp>` | 与同步 `query` 相同的条件过滤与分页规则 |
| `searchAsync(SearchReq)` | `CompletableFuture<SearchResp>` | 与同步 `search` 相同的向量搜索与调参规则 |
| `hybridSearchAsync(HybridSearchReq)` | `CompletableFuture<SearchResp>` | 与同步 `hybridSearch` 相同的多路召回与融合规则 |

```java
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.response.GetResp;
import java.util.Collections;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

CompletableFuture<GetResp> future = client.getAsync(GetReq.builder()
        .collectionName(collection)
        .ids(Collections.<Object>singletonList(1L))
        .build());
GetResp response = future.get(5, TimeUnit.SECONDS);
```

- **异步执行**：异步读取使用与 `maxConnections` 匹配的并发工作池和有界等待队列（默认 32，可通过 `asyncQueueCapacity` 配置），提交时即冻结当前逻辑库快照。SDK 不复制请求对象，正常完成前须由调用者保持请求及嵌套可变参数不变。队列已满或客户端关闭后提交会返回失败的 Future。
- **期限与回调**：执行期限从同步读取开始计算。`CompletableFuture.cancel` 会立即使 Future 进入完成状态，但不保证终止排队或执行中的后台 JDBC/SQL 任务。取消后仍须保持请求对象及其嵌套可变参数不变，直至后台任务实际结束；建议不要复用已提交的可变请求对象。标准 CompletableFuture 非 Async 回调可在完成线程同步执行；耗时回调应使用 thenApplyAsync 等方法和调用者 executor。关闭真实 SQL 资源不等待用户回调。
