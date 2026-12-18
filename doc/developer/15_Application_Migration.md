# 应用迁移指南

> **迁入阶段**：本文客户端能力随 PR2～PR3 迁入后可用；文中 `examples/` 完整示例待 PR4 迁入后可运行。准备步骤见 [安装指南](01_Installation.md)。

本 SDK 保留官方 `io.milvus:milvus-sdk-java:3.0.12` 的全部常用请求/返回 DTO 与向量类型，已有 Milvus Java 应用只需替换依赖、客户端类与连接配置，即可将向量能力迁移至 openGauss。

## 依赖、Import 与连接迁移

| 迁移项 | 原生 Milvus 应用 | openGauss 适配应用 |
| --- | --- | --- |
| Maven 依赖 | `io.milvus:milvus-sdk-java:3.0.12` | 引入本地安装的 `org.opengauss:opengauss-milvus-sdk:0.1.0-SNAPSHOT` |
| Client 类型 | `io.milvus.v2.client.MilvusClientV2` | `org.opengauss.milvus.OpenGaussMilvusClient` |
| 连接配置 | `io.milvus.v2.client.ConnectConfig`（URI / Token） | `org.opengauss.milvus.JdbcConnectionConfig` |
| 请求与返回 DTO | `io.milvus.v2.service...` | **保持不变**，继续使用 `3.0.12` 官方类与 Builder |
| 逻辑库切换 | `ConnectConfig.dbName` / `useDatabase` | `client.useDatabase(name)` 或请求级 `databaseName` |
| 迭代器类型 | `QueryIterator` / `SearchIteratorV2` | 改为 `OpenGaussQueryIterator` / `OpenGaussSearchIterator`（支持 `try-with-resources`） |
| 资源关闭 | `finally { client.close(...); }` | `OpenGaussMilvusClient` 实现 `AutoCloseable`，推荐 `try-with-resources` |

安装步骤见 [安装指南](01_Installation.md)，连接配置与传输层安全协议选项见 [连接管理](02_Client_Connection.md)。如工程中存在旧版 `2.x` Milvus SDK 依赖，请先通过 `mvn dependency:tree` 清理冲突版本，并确保 classpath 中只包含唯一的 openGauss JDBC 驱动 jar。

## 复用核心业务检索逻辑

应用可以将业务检索模块抽离为基于标准请求/返回的函数或接口，而不直接绑定特定客户端构造细节。例如：

```java
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.response.SearchResp;
import java.util.function.Function;

Function<SearchReq, SearchResp> search = client::search;
SearchResp response = search.apply(request);
```

迁移业务代码时，请注意按具体指标解释 `score` 语义：例如 `L2` 为距离越小越相近，而 `IP`、`COSINE` 与 `BM25` 为分值越大越相近。

待 PR4 迁入 `examples/` 工程后，以下对比命令才可运行。届时先按 [安装指南](01_Installation.md#构建并运行公开示例待-pr4-迁入-examples-后启用) 编译示例并注入环境变量。支持双后端运行的对比示例为 `examples/src/main/java/org/opengauss/milvus/example/ExampleMigration.java`，可通过同一套业务方法验证 openGauss 与原生 Milvus 的核心流程：

```bash
cd examples
CP="target/classes:$(cat target/classpath.txt)"
# 运行 openGauss 模式
java -cp "$CP" org.opengauss.milvus.example.ExampleMigration
```

如需连接原生 Milvus 对照运行，可额外显式传入 `--native` 并配置 `MILVUS_URI`（及可选 `MILVUS_TOKEN`）：

```bash
java -cp "$CP" org.opengauss.milvus.example.ExampleMigration --native
```

Windows 下请使用 `;` 分隔 classpath。

## 上层三方库集成注意（如 LangChain4j）

由于 `OpenGaussMilvusClient` 采用组合模式、未继承 `MilvusClientV2`，如项目中直接使用了强依赖 `MilvusClientV2` 具体类或使用旧版 V1 客户端的三方封装库（例如早期版本或绑定 `MilvusClientV2` Builder 形参的 EmbeddingStore 实现），无法直接将 `OpenGaussMilvusClient` 作为实参传入其构造器。

迁移此类集成时建议：
1. 在业务层实现轻量的 `EmbeddingStore`（或检索网关）适配，直接调用 `OpenGaussMilvusClient` 提供的建集合、写入、搜索与删除方法；
2. 核对三方组件实际使用的 Milvus 版本、JDK 版本（本 SDK 兼容 Java 8 及以上）以及隐含调用的接口交集。

## 迁移验证检查要点

完成代码替换后，建议结合实际业务场景逐项核对：
- 逻辑库切换与显式分区读取范围是否符合预期；
- Int64 大整数主键、VarChar 特殊字符主键以及可空字段默认值规则；
- 向量索引类型选择（精确扫描与 `HNSW`/`IVF` 近似召回）及相似度/距离方向；
- `upsert` 与 `partialUpdate=true` 的覆盖差异；
- 查询与搜索迭代器的类型替换及显式 `close()` 释放；
- 异步读取的并发排队配置与异常处理逻辑（`getCommitOutcome()` 状态判断）。
