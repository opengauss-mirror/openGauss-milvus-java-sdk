# 构建、分发与许可说明

本仓库 `openGauss-milvus-java-sdk` 在根目录直接作为独立 Maven 工程构建，通过标准 JDBC 依赖对接 `org.opengauss:opengauss-jdbc`，不修改驱动源码或 SPI。

## 环境与构建命令

要求 **Java 8 及以上**、**Maven 3.6.3 及以上**。当前 PR1 阶段从仓库根目录执行：

```bash
mvn -B clean test
mvn -B clean install
```

构建产物生成在 `target/` 下：
- `opengauss-milvus-sdk-0.1.0-SNAPSHOT.jar`：SDK 核心编译类与资源文件（未采用 shading 打包第三方依赖）；
- `opengauss-milvus-sdk-0.1.0-SNAPSHOT-sources.jar`：SDK 源码包（Javadoc JAR 将在 PR2 迁入首批公开 API 类时同步启用并在 Java 8 下验证）。

由于未合并重打包第三方 jar，在业务工程中使用时请通过 Maven 引入依赖，以确保传递依赖（官方 `milvus-sdk-java:3.0.12` 与 `opengauss-jdbc`）正确进入运行时 classpath。

## 运行示例工程（待 PR4 迁入后启用）

独立示例工程 `examples/` 将在 PR4 随完整客户端能力一并迁入（当前 PR1 阶段仓库尚无 `examples/pom.xml`）。迁入完成后，可先构建示例工程再注入数据库连接环境变量运行：

```bash
mvn -B -f examples/pom.xml clean verify dependency:build-classpath \
  -Dmdep.outputFile=target/classpath.txt
cd examples
CP="target/classes:$(cat target/classpath.txt)"
java -cp "$CP" org.opengauss.milvus.example.ExampleBasic
```

Windows 环境请使用 `;` 分隔 classpath（全部类说明届时见 `examples/README.md`）。

## 运行时依赖与开源许可证

`opengauss-milvus-sdk-0.1.0-SNAPSHOT.jar` 内包含 `META-INF/LICENSE` 与 `META-INF/NOTICE`：
- 本 SDK 源码采用 **MulanPSL-2.0** 协议（根目录 `LICENSE` 直接打包进入主 JAR `META-INF/LICENSE`）；
- 传递依赖中的 `org.opengauss:opengauss-jdbc` 采用 **BSD-2-Clause** 协议；
- 传递依赖中的 `io.milvus:milvus-sdk-java` 采用 **Apache-2.0** 协议，其余传递依赖各自遵循其原始声明协议；
- 适配 SDK 本身不定义新的 `java.sql.Driver` SPI，驱动注册仍由所选用的 JDBC 驱动包提供。

可通过以下命令查看打包内容与完整运行时依赖树：

```bash
jar tf target/opengauss-milvus-sdk-0.1.0-SNAPSHOT.jar
mvn -B dependency:tree -Dscope=runtime
```

## 单元测试与实库运行说明

- 当前 PR1 阶段可执行 `mvn -B test`，运行轻量级本地冒烟单元测试（不连接外部 openGauss 实例）；
- 完整向量能力、索引构建与并发行为需要在已开启向量扩展的真实 openGauss 实例上验证；`PlanSuite`、`IntegrationSupport` 实库回归套件与 `examples/` 示例工程将在 PR4 迁入，届时可通过标准输入传入独立测试 Schema 的数据库连接 Properties 运行全量或按编号筛选的实库契约验证（连接密码放受控输入文件，不写命令行）。

如需了解更多接口支持范围与迁移指导，请参考 [API 兼容说明](00_API_Compatibility.md)、[公开接口契约](14_API_Reference.md) 与 [应用迁移指南](15_Application_Migration.md)。
