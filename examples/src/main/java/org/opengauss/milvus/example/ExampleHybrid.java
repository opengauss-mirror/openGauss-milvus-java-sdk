/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * openGauss is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *
 *          http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

package org.opengauss.milvus.example;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import io.milvus.common.clientenum.FunctionType;
import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.vector.request.AnnSearchReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.HybridSearchReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.UpsertReq;
import io.milvus.v2.service.vector.request.data.EmbeddedText;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.request.ranker.RRFRanker;
import io.milvus.v2.service.vector.request.ranker.WeightedRanker;
import io.milvus.v2.service.vector.response.SearchResp;

import org.opengauss.milvus.OpenGaussMilvusClient;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

/**
 * Demonstrates BM25 full-text search with live corpus updates, multi-vector schemas,
 * RRF and Weighted hybrid fusion, and concurrent async reads.
 *
 * @since 0.1.0
 */
public final class ExampleHybrid {
    private ExampleHybrid() {
    }

    /**
     * Runs BM25, multi-vector, hybrid fusion, and async read examples on one disposable collection.
     *
     * @param arguments unused command-line arguments
     * @throws InterruptedException if interrupted while awaiting async futures
     * @throws ExecutionException if an async read fails
     * @throws TimeoutException if an async read exceeds its wait timeout
     */
    public static void main(String[] arguments)
            throws InterruptedException, ExecutionException, TimeoutException {
        String name = ExampleSupport.name("hybrid");
        try (ExampleSupport.Fixture fixture = ExampleSupport.fixture(name, schema(name))) {
            OpenGaussMilvusClient client = fixture.client;
            seedAndIndex(client, name);
            verifyMultiVectorAndBm25(client, name);
            verifyHybridFusion(client, name);
            verifyAsyncReads(client, name);
        }
        ExampleSupport.output("BM25, multi-vector, RRF/Weighted hybrid and async reads: OK");
    }

    private static CreateCollectionReq schema(String name) {
        CreateCollectionReq.CollectionSchema schema =
                CreateCollectionReq.CollectionSchema.builder().enableDynamicField(false).build();
        schema.addField(AddFieldReq.builder()
                .fieldName("id").dataType(DataType.Int64).isPrimaryKey(true).autoID(false).build());
        schema.addField(AddFieldReq.builder()
                .fieldName("text").dataType(DataType.VarChar).maxLength(512).enableAnalyzer(true).build());
        schema.addField(AddFieldReq.builder()
                .fieldName("dense_a").dataType(DataType.FloatVector).dimension(2).build());
        schema.addField(AddFieldReq.builder()
                .fieldName("dense_b").dataType(DataType.FloatVector).dimension(3).build());
        schema.addField(AddFieldReq.builder()
                .fieldName("sparse").dataType(DataType.SparseFloatVector).build());
        schema.addFunction(CreateCollectionReq.Function.builder()
                .name("text_bm25").functionType(FunctionType.BM25)
                .inputFieldNames(Collections.singletonList("text"))
                .outputFieldNames(Collections.singletonList("sparse")).build());
        return CreateCollectionReq.builder().collectionName(name).collectionSchema(schema).build();
    }

    private static void seedAndIndex(OpenGaussMilvusClient client, String name) {
        ExampleSupport.insertRows(client, name,
                hybridRow(1L, "database vector search", "[0,0]", "[3,0,0]"),
                hybridRow(2L, "database transaction", "[1,0]", "[2,0,0]"),
                hybridRow(3L, "unrelated topic", "[3,0]", "[0,0,0]"));
        client.createIndex(CreateIndexReq.builder().collectionName(name).indexParams(Arrays.asList(
                IndexParam.builder().fieldName("dense_a").indexName("idx_a")
                        .indexType(IndexParam.IndexType.FLAT).metricType(IndexParam.MetricType.L2).build(),
                IndexParam.builder().fieldName("dense_b").indexName("idx_b")
                        .indexType(IndexParam.IndexType.FLAT).metricType(IndexParam.MetricType.L2).build(),
                IndexParam.builder().fieldName("sparse").indexName("idx_bm25")
                        .indexType(IndexParam.IndexType.SPARSE_INVERTED_INDEX)
                        .metricType(IndexParam.MetricType.BM25).build())).build());
        client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
    }

    private static void verifyMultiVectorAndBm25(OpenGaussMilvusClient client, String name) {
        Object nearestB = client.search(SearchReq.builder().collectionName(name).annsField("dense_b")
                .data(Collections.singletonList(new FloatVec(Arrays.asList(0F, 0F, 0F))))
                .limit(1).build()).getSearchResults().get(0).get(0).getId();
        ExampleSupport.require(Long.valueOf(3L).equals(nearestB), "dense_b nearest is row 3");

        client.upsert(UpsertReq.builder().collectionName(name)
                .data(Collections.singletonList(hybridRow(2L, "changed text", "[1,0]", "[2,0,0]"))).build());
        List<SearchResp.SearchResult> bm25Hits = client.search(SearchReq.builder().collectionName(name)
                .annsField("sparse").data(Collections.singletonList(new EmbeddedText("database")))
                .limit(3).outputFields(Collections.singletonList("text")).build())
                .getSearchResults().get(0);
        ExampleSupport.require(bm25Hits.size() == 1 && Long.valueOf(1L).equals(bm25Hits.get(0).getId()),
                "BM25 corpus updates transactionally on upsert");
    }

    private static void verifyHybridFusion(OpenGaussMilvusClient client, String name) {
        List<AnnSearchReq> routes = Arrays.asList(
                AnnSearchReq.builder().vectorFieldName("dense_a").limit(3)
                        .vectors(Collections.singletonList(new FloatVec(Arrays.asList(0F, 0F)))).build(),
                AnnSearchReq.builder().vectorFieldName("dense_b").limit(3)
                        .vectors(Collections.singletonList(new FloatVec(Arrays.asList(0F, 0F, 0F)))).build(),
                AnnSearchReq.builder().vectorFieldName("sparse").limit(3)
                        .vectors(Collections.singletonList(new EmbeddedText("database"))).build());
        SearchResp rrf = client.hybridSearch(HybridSearchReq.builder().collectionName(name)
                .searchRequests(routes).ranker(RRFRanker.builder().k(60).build()).limit(2).build());
        SearchResp weighted = client.hybridSearch(HybridSearchReq.builder().collectionName(name)
                .searchRequests(routes.subList(0, 2))
                .ranker(WeightedRanker.builder().weights(Arrays.asList(0.2F, 0.8F)).build())
                .limit(2).build());
        ExampleSupport.require(!rrf.getSearchResults().get(0).isEmpty()
                && !weighted.getSearchResults().get(0).isEmpty(), "Both RRF and Weighted fusion return hits");
    }

    private static void verifyAsyncReads(OpenGaussMilvusClient client, String name)
            throws InterruptedException, ExecutionException, TimeoutException {
        CompletableFuture<?> getFuture = client.getAsync(
                GetReq.builder().collectionName(name).ids(Collections.<Object>singletonList(1L)).build());
        CompletableFuture<?> queryFuture = client.queryAsync(
                QueryReq.builder().collectionName(name).filter("id >= 1").limit(3).build());
        CompletableFuture<?> searchFuture = client.searchAsync(SearchReq.builder().collectionName(name)
                .annsField("dense_a")
                .data(Collections.singletonList(new FloatVec(Arrays.asList(0F, 0F)))).limit(2).build());
        CompletableFuture<?> hybridFuture = client.hybridSearchAsync(HybridSearchReq.builder()
                .collectionName(name)
                .searchRequests(Collections.singletonList(AnnSearchReq.builder().vectorFieldName("sparse")
                        .vectors(Collections.singletonList(new EmbeddedText("database"))).limit(2).build()))
                .ranker(RRFRanker.builder().k(60).build()).limit(2).build());
        CompletableFuture.allOf(getFuture, queryFuture, searchFuture, hybridFuture).get(10, TimeUnit.SECONDS);
    }

    private static JsonObject hybridRow(long id, String text, String denseA, String denseB) {
        JsonObject row = new JsonObject();
        row.addProperty("id", id);
        row.addProperty("text", text);
        row.add("dense_a", JsonParser.parseString(denseA));
        row.add("dense_b", JsonParser.parseString(denseB));
        return row;
    }
}
