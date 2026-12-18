# 安装与环境准备

> **当前 PR1 阶段说明**：本批 PR 仅交付根目录 Maven 工程骨架、依赖冒烟单测与完整开发者文档，可直接执行 `mvn -B clean test` 与 `mvn -B clean install`；客户端实现随 PR2～PR3 迁入，`examples/` 示例工程随 PR4 迁入。

`openGauss-milvus-java-sdk` 是独立的 Maven 工程，支持在任意已开启向量能力的 openGauss 实例上独立构建与使用。构建过程本身不依赖运行中的数据库。

## 环境要求

- **JDK**：Java 8 或更高版本。
- **构建工具**：Maven 3.6.3 及以上版本。
- **openGauss 服务端**：已启用向量数据类型（`pg_catalog.vector`）及相应距离算子的 openGauss 实例，推荐准备独立隔离库用于开发与测试。
- **数据库权限**：所用数据库账号需具备连接权限，以及目标 Schema 下的建表、建索引与操作序列权限。

## 构建并本地安装 SDK

从仓库根目录执行以下命令，将 SDK 编译并安装到本地 Maven 仓库：

```bash
mvn clean install
```

随后在应用工程的 `pom.xml` 中添加依赖：

```xml
<dependency>
  <groupId>org.opengauss</groupId>
  <artifactId>opengauss-milvus-sdk</artifactId>
  <version>0.1.0-SNAPSHOT</version>
</dependency>
```

> 本模块会传递引入 `io.milvus:milvus-sdk-java:3.0.12` 的公开对象依赖及默认 `org.opengauss:opengauss-jdbc:7.0.0-og` 驱动。

## 切换自定义 JDBC 驱动版本（可选）

如果下游应用需要使用源码编译或指定版本的 openGauss JDBC 驱动，请先将对应 jar（确认包内包含 `org.opengauss.Driver`）安装到本地仓库：

```bash
mvn install:install-file \
  -Dfile=output/opengauss-jdbc-7.0.0-custom.jar \
  -DgroupId=org.opengauss \
  -DartifactId=opengauss-jdbc \
  -Dversion=7.0.0-custom \
  -Dpackaging=jar
```

由于 SDK 安装进本地 Maven 仓库后的 POM 仍保留默认驱动版本属性 `7.0.0-og`（构建 SDK 时传 `-Dopengauss.jdbc.version` 不会改写已安装的 POM），下游应用应在**自身的 `pom.xml`** 中通过 `<dependencyManagement>` 显式覆盖驱动版本：

```xml
<dependencyManagement>
  <dependencies>
    <dependency>
      <groupId>org.opengauss</groupId>
      <artifactId>opengauss-jdbc</artifactId>
      <version>7.0.0-custom</version>
    </dependency>
  </dependencies>
</dependencyManagement>
```

配置完成后，在下游应用工程中运行以下命令确认实际解析版本且无多版本驱动冲突：

```bash
mvn dependency:tree -Dincludes=org.opengauss:opengauss-jdbc
```

## 构建并运行公开示例（待 PR4 迁入 `examples/` 后启用）

待 PR4 迁入 `examples/` 示例工程后，可按以下步骤独立构建并运行示例（当前 PR1 阶段仓库尚不包含 `examples/pom.xml`）：

```bash
mvn -f examples/pom.xml clean verify dependency:build-classpath -Dmdep.outputFile=target/classpath.txt
```

运行示例前，通过环境变量注入连接地址、用户名、密码及可选初始 Schema（推荐采用交互式输入保存密码）：

```bash
export OPENGAUSS_JDBC_URL='jdbc:opengauss://db.example:5432/vectors'
export OPENGAUSS_USER='example_user'
export OPENGAUSS_SCHEMA='example_schema'
read -r -s -p 'Enter database password ' OPENGAUSS_PASSWORD
export OPENGAUSS_PASSWORD

cd examples
CP="target/classes:$(cat target/classpath.txt)"
java -cp "$CP" org.opengauss.milvus.example.ExampleBasic
```

在 Windows 环境下请将上述 `CP` 中的冒号 `:` 替换为分号 `;`。所有示例均只操作随机生成的临时集合并在退出时自动清理，全部示例列表与说明请见 示例目录（`examples/README.md`，随 PR4 示例工程迁入）。

## 常见问题排查

| 现象 | 排查建议 |
| --- | --- |
| Maven 解析不到 `0.1.0-SNAPSHOT` | 确认已先执行 `mvn clean install`，且与业务工程使用同一本地 Maven 仓库 |
| `No suitable driver` 或找不到 `org.opengauss.Driver` | 确认驱动 jar 真实有效、URL 以 `jdbc:opengauss://` 开头，且无多个冲突驱动包 |
| 报错 `type vector does not exist` 或缺少距离算子 | 确认目标 openGauss 实例已安装并启用向量扩展（普通数据库或未启用扩展的库无法支持向量检索） |
| 缺少建表、建 Schema 或序列权限 | 检查当前连接用户的角色授权，确认对默认 Schema 或目标逻辑库具备写权限 |
| 示例提示缺少环境变量 | 示例启动时校验连接所需环境变量，确认 `OPENGAUSS_JDBC_URL`、`OPENGAUSS_USER`、`OPENGAUSS_PASSWORD` 已正确导出 |
