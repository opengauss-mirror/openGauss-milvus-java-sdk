# 快速开始

本指南展示通过 `OpenGaussMilvusClient` 和官方 `3.0.12` 请求/返回对象，在 openGauss 上完成连接建立、集合创建、索引加载、数据写入、主键读取、向量搜索与资源释放的目标同步流程。

开始前请先完成 [安装指南](01_Installation.md) 中的构建步骤，或了解全部支持范围见 [兼容说明](00_API_Compatibility.md)。

## 准备根 Schema

SDK 不会创建根 Schema。未指定根或驱动搜索路径时，默认使用 `milvus`。如果目标数据库中没有这个 Schema，连接初始化可能报 SQLSTATE `3F000`。

下面的示例显式使用专用 Schema。请管理员在 JDBC URL 指向的数据库中为已有的示例账号执行一次以下语句，将 `example_user` 换成实际账号。

```sql
CREATE SCHEMA example_schema AUTHORIZATION example_user;
```

已有专用 Schema 时可跳过创建。请确认运行账号具有该 Schema 的 `USAGE` 和 `CREATE` 权限，并使用同一对象所有者运行读写示例。按[安装指南](01_Installation.md#构建并运行公开示例)设置连接环境变量，将 `OPENGAUSS_SCHEMA` 设为 `example_schema` 或实际专用 Schema 名。

## 完整接入示例

下面的代码演示了独立的端到端流程（读取环境变量中的连接信息，建表并创建 `L2/FLAT` 索引、插入一条记录、按主键读取并做近邻搜索，最后清理集合）：

```java
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import io.milvus.v2.common.ConsistencyLevel;
import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.GetResp;
import io.milvus.v2.service.vector.response.InsertResp;
import io.milvus.v2.service.vector.response.SearchResp;
import org.opengauss.milvus.JdbcConnectionConfig;
import org.opengauss.milvus.OpenGaussMilvusClient;

import java.util.Arrays;
import java.util.Collections;
import java.util.UUID;

public class QuickStart {
    private static String requiredEnv(String name) {
        String value = System.getenv(name);
        if (value == null || value.trim().isEmpty()) {
            throw new IllegalStateException("Missing environment variable: " + name);
        }
        return value;
    }

    public static void main(String[] args) {
        JdbcConnectionConfig config = JdbcConnectionConfig.builder()
                .url(requiredEnv("OPENGAUSS_JDBC_URL"))
                .user(requiredEnv("OPENGAUSS_USER"))
                .rootSchema(requiredEnv("OPENGAUSS_SCHEMA"))
                .password(requiredEnv("OPENGAUSS_PASSWORD").toCharArray())
                .build();

        String collectionName = "quick_start_demo_" + UUID.randomUUID().toString().replace("-", "");
        long key = 9007199254740993L;

        try (OpenGaussMilvusClient client = new OpenGaussMilvusClient(config)) {
            CreateCollectionReq.CollectionSchema schema = client.createSchema();
            schema.addField(AddFieldReq.builder().fieldName("id").dataType(DataType.Int64)
                    .isPrimaryKey(true).autoID(false).build());
            schema.addField(AddFieldReq.builder().fieldName("title").dataType(DataType.VarChar)
                    .maxLength(256).build());
            schema.addField(AddFieldReq.builder().fieldName("embedding").dataType(DataType.FloatVector)
                    .dimension(2).build());

            IndexParam indexParam = IndexParam.builder()
                    .fieldName("embedding")
                    .indexType(IndexParam.IndexType.FLAT)
                    .metricType(IndexParam.MetricType.L2)
                    .build();

            client.createCollection(CreateCollectionReq.builder()
                    .collectionName(collectionName)
                    .collectionSchema(schema)
                    .consistencyLevel(ConsistencyLevel.STRONG)
                    .build());

            try {
                client.createIndex(CreateIndexReq.builder()
                        .collectionName(collectionName)
                        .indexParams(Collections.singletonList(indexParam))
                        .build());
                client.loadCollection(LoadCollectionReq.builder().collectionName(collectionName).build());

                JsonArray vector = new JsonArray();
                vector.add(3.0F);
                vector.add(4.0F);

                JsonObject row = new JsonObject();
                row.addProperty("id", key);
                row.addProperty("title", "示例文档");
                row.add("embedding", vector);

                InsertResp inserted = client.insert(InsertReq.builder()
                        .collectionName(collectionName)
                        .data(Collections.singletonList(row))
                        .build());

                GetResp read = client.get(GetReq.builder()
                        .collectionName(collectionName)
                        .ids(Collections.<Object>singletonList(key))
                        .build());

                SearchResp found = client.search(SearchReq.builder()
                        .collectionName(collectionName)
                        .data(Collections.singletonList(new FloatVec(new float[] {0F, 0F})))
                        .limit(1)
                        .outputFields(Arrays.asList("id", "title"))
                        .build());

                System.out.println("insert=" + inserted.getInsertCnt()
                        + ", read=" + read.getQueryResults().size()
                        + ", score=" + found.getSearchResults().get(0).get(0).getScore());
            } finally {
                client.dropCollection(DropCollectionReq.builder().collectionName(collectionName).build());
            }
        }
    }
}
```

## 运行仓库内置示例

先按 [安装指南](01_Installation.md#构建并运行公开示例) 编译示例并注入环境变量。

```bash
cd examples
CP="target/classes:$(cat target/classpath.txt)"
java -cp "$CP" org.opengauss.milvus.example.ExampleBasic
```

写入操作在返回前即已提交事务。`L2` 返回平方欧氏距离（距离越小越相似），`IP` 与 `COSINE` 返回相似度（分数越大越相似）。

## 按场景继续阅读

| 功能场景 | 推荐指南 | 对应示例类 |
| --- | --- | --- |
| JDBC 直连配置、传输层安全协议 加密、超时控制与错误处理 | [连接管理](02_Client_Connection.md) | `ExampleBasic` |
| Schema 设计、索引加载、别名与字段变更 | [集合管理](03_Collection_Management.md) | `ExampleCollection` |
| 插入、AutoID、更新与删除 | [实体读写](04_Entity_CRUD.md), [JSON 与动态字段](10_JSON_Dynamic.md) | `ExampleCrud` |
| 主键读取、标量/JSON 过滤与查询迭代器 | [查询与搜索](05_Query_Search.md) | `ExampleQuery` |
| 多类型向量、HNSW/IVF、BM25、混合检索与异步读取 | [向量搜索](06_Vector_Search.md), [混合检索](13_Hybrid_Search.md) | `ExampleSearch`, `ExampleHybrid` |
| 逻辑数据库与显式分区 | [逻辑数据库与分区](08_Database_Partition.md) | `ExampleDatabasePartition` |
| 完整接口契约与迁移参考 | [公开接口与对象契约](14_API_Reference.md), [应用迁移](15_Application_Migration.md) | `ExampleMigration` |
