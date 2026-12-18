# 混合检索

> **迁入阶段**：本文客户端能力随 PR2～PR3 迁入后可用；文中 `examples/` 完整示例待 PR4 迁入后可运行。准备步骤见 [安装指南](01_Installation.md)。

`OpenGaussMilvusClient.hybridSearch(HybridSearchReq)` 复用官方 `HybridSearchReq`、`AnnSearchReq`、`RRFRanker` / `WeightedRanker` 与 `SearchResp`，支持在同一个集合内联合多路不同字段（包括不同维度的稠密向量、低精度/二进制/稀疏向量以及 `BM25` 文本搜索）在同一事务内召回并进行分数融合排序。

使用前请先按 [多向量字段和独立索引](03_Collection_Management.md#多向量字段和独立索引) 为各检索字段建索引并加载集合。完整示例见 `examples/src/main/java/org/opengauss/milvus/example/ExampleHybrid.java`。

## 基本调用示例

```java
import io.milvus.v2.service.vector.request.AnnSearchReq;
import io.milvus.v2.service.vector.request.HybridSearchReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.request.ranker.WeightedRanker;
import io.milvus.v2.service.vector.response.SearchResp;
import java.util.Arrays;
import java.util.Collections;

SearchResp result = client.hybridSearch(HybridSearchReq.builder()
        .collectionName(collection)
        .searchRequests(Arrays.asList(
                AnnSearchReq.builder()
                        .vectorFieldName("dense_a")
                        .limit(4)
                        .vectors(Collections.singletonList(new FloatVec(Arrays.asList(1F, 0F))))
                        .build(),
                AnnSearchReq.builder()
                        .vectorFieldName("dense_b")
                        .limit(4)
                        .vectors(Collections.singletonList(new FloatVec(Arrays.asList(0F, 1F, 0F))))
                        .build()))
        .ranker(WeightedRanker.builder().weights(Arrays.asList(0.2F, 0.8F)).build())
        .limit(2)
        .outFields(Collections.singletonList("label"))
        .build());
```

- **候选与窗口**：每路 `AnnSearchReq.limit` 控制该路各自返回的候选集大小；顶层 `HybridSearchReq.limit`（及 `offset`）作用于全部路融合去重后的最终结果窗口。若某实体仅出现在部分召回路中，未命中路对其融合分数的贡献记为 `0`。
- **结果合并规则**：按输入 query 位置分组返回结果并保留空组；按逻辑主键去重合并，同一主键被多路同时命中时，其投影 `entity` 优先采用请求顺序中最早命中的那一路；同分记录按主键顺序稳定输出。

## 融合排序器（Ranker 与 Function）

| 配置方式 | 说明与计算规则 |
| --- | --- |
| 省略 `ranker` 与 `functionScore` | 默认采用 `RRF` 融合，`k = 60` |
| `RRFRanker` | 第 $i$ 路排名 $r$（从 1 开始）贡献 $\frac{1}{k + r}$，各路累加后降序排列；`0 < k < 16384` |
| `WeightedRanker` | 传入与路数一致的权重（每路 `0..1`）；默认 `norm_score=false` |
| 泛型 `RERANK` Function / `FunctionScore` | 支持设置 `reranker="rrf"`（`k`）或 `reranker="weighted"`（`weights`、`norm_score`，此泛型方式省略 `norm_score` 时默认 `true`），与 `ranker` 互斥 |

### `WeightedRanker` 归一化与方向规则

- **当 `norm_score=false`（`WeightedRanker` 默认；泛型 Function 需显式设置）**：
  - 所有路均为距离指标（`L2`、`HAMMING`、`JACCARD`）时，直接对原距离加权并**升序**排列；
  - 所有路均为相似度指标（`IP`、`COSINE`、`BM25`）时，直接对原分数加权并**降序**排列；
  - 混合距离指标与相似度指标时，仅将距离值 $d$ 映射为 $1 - \frac{2\arctan(d)}{\pi}$，再与相似度原值加权后**降序**排列（由于 `BM25` 等相似度分值可能大于 `1`，不归一化时勿将其等同于 `[0,1]` 概率）。
- **当 `norm_score=true`**：
  - 所有路统一归一化为相似度得分后加权**降序**排列：`L2`/`HAMMING`/`JACCARD` 使用 $1 - \frac{2\arctan(d)}{\pi}$；`COSINE` 使用 $\frac{1+s}{2}$；`IP` 使用 $0.5 + \frac{\arctan(s)}{\pi}$；`BM25` 使用 $\frac{2\arctan(s)}{\pi}$。

通过官方 `Function` 开启显式归一化示例：

```java
import io.milvus.common.clientenum.FunctionType;
import io.milvus.v2.service.collection.request.CreateCollectionReq;

CreateCollectionReq.Function ranker = CreateCollectionReq.Function.builder()
        .functionType(FunctionType.RERANK)
        .param("reranker", "weighted")
        .param("weights", "[0.2,0.8]")
        .param("norm_score", "true")
        .build();
```

`roundDecimal` 支持 `-1`（不舍入）或 `0..6`（融合排序及分页后按 `HALF_UP` 舍入最终 `Float` 分数）。

## 单路参数、约束与资源上限

- **单路参数**：每路 `AnnSearchReq` 支持普通检索的 `expr`/`filter`（均非空时须相同）、`filterTemplateValues`、以及 `params` 中的 `metric_type`、`radius`、`range_filter`、`ef`、`nprobe`。各路若同时指定了冲突的 `ef` 或 `nprobe` 值会被拒绝。
- **事务一致性**：整个 `hybridSearch` 会在同一个数据库连接与事务内执行参数校验、多路召回和融合排序，任意一路失败整体回滚，不会返回半组结果。

| 资源 / 参数项 | 支持上限 |
| --- | --- |
| 检索路数 | `1..4` 路，每路必须显式指定 `vectorFieldName` |
| 每路 query 数 | `1..128` 条，且各路条数须完全一致 |
| 单路候选 `limit` | `1..16384` |
| 全部路与 query 的候选总数 | `sum(limit_i * nq) <= 16384` |
| 融合输出窗口 | `limit > 0`，`offset >= 0`，且 `limit + offset <= 16384` |
| 单次调用超时 | 取得执行锁后的全部召回与融合计算共享客户端 `queryTimeoutSeconds` 预算 |

> 当前暂不支持分组混合检索（`groupByFieldName`）、带权重 RRF、多级 Ranker 链或外部重排服务。
