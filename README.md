# openGauss Milvus 兼容 Java SDK

> **仓库迁入进度**：当前为 PR1（根 Maven 工程骨架、MulanPSL-2.0 开源合规与完整开发者文档）。核心底座与资源管理（PR2）、过滤与读写检索/BM25/混合重排/迭代器（PR3）、实库集成测试与独立示例工程（PR4）将按序合入。

本 SDK 面向需要从 Milvus 生态平滑迁移或直接基于 openGauss 向量能力构建检索应用的 Java 开发者，复用官方 `io.milvus:milvus-sdk-java:3.0.12` 的请求/返回对象与向量类型，通过标准 JDBC 接口对接 openGauss。入口类为 `org.opengauss.milvus.OpenGaussMilvusClient`。

## 快速安装与验证

环境要求：**Java 8 及以上**、**Maven 3.6.3 及以上**（实际业务运行需已启用向量能力的目标 openGauss 数据库实例）。

当前 PR1 阶段仅交付根目录 Maven 工程骨架、开源合规声明、依赖冒烟单测与完整开发者文档，可直接从仓库根目录执行：

```bash
mvn -B clean test
mvn -B clean install
```

本地安装完成后即可在应用 `pom.xml` 中声明 `org.opengauss:opengauss-milvus-sdk:0.1.0-SNAPSHOT`（客户端入口 `OpenGaussMilvusClient` 将在 PR2～PR3 迁入，独立示例工程 `examples/` 与实库测试套件将在 PR4 迁入）。更多构建与配置细节请参考 [安装指南](doc/developer/01_Installation.md) 与 [构建与许可说明](doc/developer/16_Build_Release.md)。

## 文档导航

建议按“快速接入 → 核心操作 → 向量检索与高级能力 → 迁移与参考”的顺序阅读：

| 文档 | 内容说明 |
| --- | --- |
| [01_Installation](doc/developer/01_Installation.md) | 环境要求、本地构建安装、驱动版本配置与环境变量说明 |
| [01_QuickStart](doc/developer/01_QuickStart.md) | 最小端到端接入示例与分功能指南导航 |
| [02_Client_Connection](doc/developer/02_Client_Connection.md) | JDBC 直连配置、传输层安全协议连接、超时控制、异常处理与异步读取 |
| [03_Collection_Management](doc/developer/03_Collection_Management.md) | Schema 定义、集合与索引生命周期、别名、字段演进、多向量、BM25 与集合维护 |
| [04_Entity_CRUD](doc/developer/04_Entity_CRUD.md) | `insert`、AutoID、批量写入传输优化、`delete`、`truncateCollection` 与完整 `upsert` |
| [05_Query_Search](doc/developer/05_Query_Search.md) | 主键读取（`get`）、条件过滤（`query`）、`count(*)` 统计与查询迭代器 |
| [06_Vector_Search](doc/developer/06_Vector_Search.md) | 稠密/低精度/二进制/稀疏向量检索、HNSW/IVF 索引、范围/分组/调参、搜索迭代器与 BM25 |
| [08_Database_Partition](doc/developer/08_Database_Partition.md) | 逻辑数据库隔离与切换、显式分区管理与部分加载 |
| [10_JSON_Dynamic](doc/developer/10_JSON_Dynamic.md) | `JSON`/`ARRAY` 字段、动态字段、部分更新（`partialUpdate`）与数组操作 |
| [13_Hybrid_Search](doc/developer/13_Hybrid_Search.md) | 多路混合检索（`RRF` 与 `Weighted` 融合排序及参数约束） |
| [12_Milvus_Object_Conversion_Rules](doc/developer/12_Milvus_Object_Conversion_Rules.md) | 数据类型映射、可空与默认值规则、低精度/二进制/稀疏向量编码规范 |
| [00_API_Compatibility](doc/developer/00_API_Compatibility.md) | 支持能力总览、参数边界及与原生 Milvus 的行为说明 |
| [14_API_Reference](doc/developer/14_API_Reference.md) | 公开接口签名、默认参数规则与返回对象属性说明 |
| [15_Application_Migration](doc/developer/15_Application_Migration.md) | 已有 Milvus 应用的依赖替换、代码迁移要点与三方框架集成说明 |
| [16_Build_Release](doc/developer/16_Build_Release.md) | 独立模块构建、运行时依赖清单与开源许可证说明 |

## 安全与使用提示

- 请通过环境变量或应用安全配置注入数据库地址与凭据，勿将明文密码写入源码、JDBC URL 或配置文件。
- SDK 通过元数据管理底层表结构与路由状态，请统一经由 SDK 接口操作集合，避免手工修改底层自动创建的表与索引对象。

## 开源许可证与第三方声明

- 本仓库源码遵循 [MulanPSL-2.0](LICENSE)（木兰宽松许可证，第 2 版），主 JAR 内 `META-INF/LICENSE` 与 `META-INF/NOTICE` 由根目录文件直接打包生成。
- 第三方开源组件清单及各自许可证说明详见 [NOTICE](NOTICE)。
