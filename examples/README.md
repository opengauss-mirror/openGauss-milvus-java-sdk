# Java 公开示例目录

本目录为独立的 Maven 示例工程，通过 8 个主题示例类覆盖连接管理、集合与索引生命周期、逻辑库与分区、CRUD 与复杂类型、查询过滤与迭代器、多种向量检索、BM25 与混合/异步检索及双后端迁移演示。所有示例均自动生成随机名称并在退出时自动清理资源，请在具备建表及序列权限的隔离测试库中运行。

## 编译与运行

先按[准备根 Schema](../doc/developer/01_QuickStart.md#准备根-schema)在目标数据库中创建专用 Schema，确认示例账号有 `USAGE` 和 `CREATE` 权限。将 `OPENGAUSS_SCHEMA` 设为该 Schema 名。若省略此变量，须预建 `milvus` 并授予相同权限。

请先按 [安装指南](../doc/developer/01_Installation.md) 完成 SDK 本地安装与示例编译，再按 [连接管理](../doc/developer/02_Client_Connection.md) 注入 `OPENGAUSS_JDBC_URL`、`OPENGAUSS_USER`、`OPENGAUSS_PASSWORD` 及可选的 `OPENGAUSS_SCHEMA` 环境变量：

```bash
cd examples
CP="target/classes:$(cat target/classpath.txt)"
java -cp "$CP" org.opengauss.milvus.example.ExampleBasic
```

替换末尾类名即可运行对应示例（Windows 下请使用 `;` 分隔 classpath）。各功能详细参数规则请参阅 [SDK 文档目录](../README.md#文档导航)。

## 示例清单

| 示例类 | 核心演示场景 |
| --- | --- |
| [ExampleBasic](src/main/java/org/opengauss/milvus/example/ExampleBasic.java) | 连接生命周期与重复 `close()`、可选 `verify-full` SSL 证书校验（`OPENGAUSS_SSL_ROOT_CERT`）、大 Int64 主键读写与 `L2` 搜索、脱敏诊断字段检查 |
| [ExampleCollection](src/main/java/org/opengauss/milvus/example/ExampleCollection.java) | 显式 Schema 与双字段快建、`flush`、`FLAT`/`HNSW` 建索引与重建、`load`/`release`、别名创建/原子切换、同库重命名与字段增改删演进 |
| [ExampleDatabasePartition](src/main/java/org/opengauss/milvus/example/ExampleDatabasePartition.java) | 多逻辑库隔离、`useDatabase` 切换、请求级 `databaseName` 路由、显式分区创建、局部加载/读写、统计与释放删除 |
| [ExampleCrud](src/main/java/org/opengauss/milvus/example/ExampleCrud.java) | 批量插入、Int64 AutoID 生成与替换、`partialUpdate=true` 部分更新、`JSON`/`ARRAY` 追加移除、动态字段 `$meta`、可空与默认值、ID/模板条件删除及 `truncateCollection` |
| [ExampleQuery](src/main/java/org/opengauss/milvus/example/ExampleQuery.java) | 原始 `VarChar` 主键读取、统计与 `count(*)`、模板参数安全绑定、`JSON`/数组/动态字段过滤与 `OpenGaussQueryIterator` 流式分页 |
| [ExampleSearch](src/main/java/org/opengauss/milvus/example/ExampleSearch.java) | 稠密向量检索、范围检索（`radius`/`range_filter`）、分组与 `roundDecimal`、`OpenGaussSearchIterator`、`Float16`/`BFloat16`、`BinaryVector`（`HAMMING`/`JACCARD`）与 `SparseFloatVector`（`IP`） |
| [ExampleHybrid](src/main/java/org/opengauss/milvus/example/ExampleHybrid.java) | `BM25` 函数集合与 `upsert` 语料同步、多向量独立建模、`RRFRanker` 与 `WeightedRanker` 混合融合、以及 `getAsync`/`queryAsync`/`searchAsync`/`hybridSearchAsync` 异步读取 |
| [ExampleMigration](src/main/java/org/opengauss/milvus/example/ExampleMigration.java) | 同一业务函数分别对接 openGauss（默认）与原生 Milvus（`--native`）的迁移演示 |

> [ExampleSupport](src/main/java/org/opengauss/milvus/example/ExampleSupport.java) 为示例工程内部共用的环境变量与测试数据辅助类，不属于 SDK 公开 API。
