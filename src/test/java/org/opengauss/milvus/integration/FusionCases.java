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

package org.opengauss.milvus.integration;

import static org.opengauss.milvus.integration.PlanFixture.equal;
import static org.opengauss.milvus.integration.PlanFixture.expected;
import static org.opengauss.milvus.integration.PlanFixture.hits;
import static org.opengauss.milvus.integration.PlanFixture.ids;
import static org.opengauss.milvus.integration.PlanFixture.reject;
import static org.opengauss.milvus.integration.PlanFixture.require;
import static org.opengauss.milvus.integration.PlanFixture.number;
import static org.opengauss.milvus.integration.PlanFixture.row;

import com.google.gson.Gson;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import io.milvus.v2.common.ConsistencyLevel;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.index.request.DescribeIndexReq;
import io.milvus.v2.service.index.request.ListIndexesReq;
import io.milvus.v2.service.index.response.DescribeIndexResp;
import io.milvus.v2.service.partition.request.CreatePartitionReq;
import io.milvus.v2.service.partition.request.LoadPartitionsReq;
import io.milvus.v2.service.vector.request.AnnSearchReq;
import io.milvus.v2.service.vector.request.DeleteReq;
import io.milvus.v2.service.vector.request.HybridSearchReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.UpsertReq;
import io.milvus.v2.service.vector.request.data.BaseVector;
import io.milvus.v2.service.vector.request.data.EmbeddedText;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.request.ranker.RRFRanker;
import io.milvus.v2.service.vector.response.SearchResp;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;

/**
 * Text corpus and two-route ranker acceptance, using the same named F fields.
 */
final class FusionCases {
    private FusionCases() {
        // Static acceptance cases only.
    }

    static AnnSearchReq route(String field, BaseVector vector, String filter) {
        return SchemaDsl.annSearch(field, Collections.singletonList(vector), 2, filter);
    }

    static SearchResp hybrid(PlanFixture f, HybridSearchReq request) throws Exception {
        return f.client.hybridSearch(request);
    }

    static void hybrid(PlanFixture f) throws Exception {
        try (PlanFixture ignored = f) {
            prepareHybrid(f);
            List<AnnSearchReq> routes = Arrays.asList(
                    route("v", new FloatVec(Arrays.asList(1F, 0F)), ""),
                    route("b", new FloatVec(Arrays.asList(1F, 0F)), ""));
            HybridSearchReq requestRrf = SchemaDsl.rrfHybrid(
                    f.name, routes, 2, Collections.singletonList("text"));
            hits(hybrid(f, requestRrf), new long[] {12, 11}, new double[] {1D / 62 + 1D / 61, 1D / 61});
            requestRrf.setRanker(RRFRanker.builder().build());
            hits(hybrid(f, requestRrf), new long[] {12, 11}, new double[] {1D / 62 + 1D / 61, 1D / 61});
            verifyWeightedRoutes(f, routes);
            verifyAsyncHybrid(f, requestRrf, routes.get(0));
            verifyHybridBoundaries(f, routes.get(0), routes.get(1));
        }
    }

    private static void verifyWeightedRoutes(PlanFixture f, List<AnnSearchReq> routes) throws Exception {
        List<List<Float>> weightPairs = Arrays.asList(Arrays.asList(1F, 0F), Arrays.asList(0F, 1F));
        long[] expectedFirst = {11L, 12L};
        for (int i = 0; i < weightPairs.size(); i++) {
            SearchResp result = hybrid(f, SchemaDsl.weightedHybrid(f.name, routes, weightPairs.get(i), 1));
            equal(1, result.getSearchResults().size(), "weighted groups");
            equal(1, result.getSearchResults().get(0).size(), "weighted limit");
            equal(expectedFirst[i],
                    number(result.getSearchResults().get(0).get(0).getId()).longValue(),
                    "weighted first");
        }
    }

    static SearchReq textRequest(PlanFixture f, String text) {
        SearchReq req = SchemaDsl.singleVectorSearch(f.name, "sparse", new EmbeddedText(text), 4);
        req.setConsistencyLevel(ConsistencyLevel.STRONG);
        req.setOutputFields(Collections.singletonList("text"));
        return req;
    }

    static void textKeys(PlanFixture f, String text, long... expected) throws Exception {
        SearchResp result = f.search(textRequest(f, text));
        List<SearchResp.SearchResult> group = result.getSearchResults().get(0);
        f.observe("SP02.text-single." + text, result);
        equal(expected.length, group.size(), "text hits");
        for (int i = 0; i < expected.length; i++) {
            equal(expected[i], number(group.get(i).getId()).longValue(), "text rank");
        }
    }

    static void text(PlanFixture f) throws Exception {
        try (PlanFixture ignored = f) {
            f.client.createCollection(textDefinition(f));
            f.isCreated = true;
            f.client.createPartition(CreatePartitionReq.builder().collectionName(f.name).partitionName("p1").build());
            f.insert(Arrays.asList(row(11, "A", "amber vector", 1, 0), row(12, "A", "cobalt graph", 0, 1)), null);
            f.insert(Arrays.asList(row(13, "B", "amber graph", -1, 0), row(14, "B", "quartz index", 3, 1)), "p1");
            f.client.createIndex(SchemaDsl.createIndexReq(
                    f.name,
                    SchemaDsl.flatIndex("v", IndexParam.MetricType.L2),
                    SchemaDsl.bm25Index("sparse", null, null)));
            f.load();
            textKeys(f, "quartz", 14);
            textKeys(f, "nonexistenttoken");
            Map<Long, Map<String, Object>> projected = f.query(f.observer,
                    f.queryRequest("id > 0").outputFields(Collections.singletonList("*")).build());
            for (Map<String, Object> entity : projected.values()) {
                require(!entity.containsKey("sparse"), "generated omitted");
            }
            ids(f.rows("id > 0"), 11L, 12L, 13L, 14L);
            f.client.upsert(UpsertReq.builder().collectionName(f.name).partitionName("p1")
                    .data(Collections.singletonList(row(14, "B", "saffron index", 3, 1))).build());
            textKeys(f, "quartz");
            textKeys(f, "saffron", 14);
            SearchResp denseSingle = f.search(f.searchRequest().build());
            hits(denseSingle, new long[] {11, 12, 13, 14}, new double[] {0, 2, 4, 5});
            f.observe("SP02.dense-single-after-update", denseSingle);
            verifyTextFusion(f);
            verifyTextPartitions(f);
        }
    }

    static void normalizedL2(PlanFixture f) throws Exception {
        try (PlanFixture ignored = f) {
            createTwoVectorCollection(f, IndexParam.MetricType.L2);
            List<JsonObject> rows = new ArrayList<>();
            float[] a = {0, .5F, 3};
            float[] b = {3, .5F, 0};
            for (int i = 0; i < 3; i++) {
                JsonObject row = row(11 + i, "A", "normalized-" + (11 + i), a[i], 0);
                row.add("b", JsonParser.parseString("[" + b[i] + ",0]"));
                rows.add(row);
            }
            f.insert(rows, null);
            List<AnnSearchReq> routes = Arrays.asList(
                    route("v", new FloatVec(Arrays.asList(0F, 0F)), ""),
                    route("b", new FloatVec(Arrays.asList(0F, 0F)), ""));
            SearchResp actual = hybrid(f, SchemaDsl.weightedHybrid(f.name, routes, Arrays.asList(.5F, .5F), 3));
            equal(1, actual.getSearchResults().size(), "normalized groups");
            equal(3, actual.getSearchResults().get(0).size(), "normalized candidates");
            SearchResp.SearchResult first = actual.getSearchResults().get(0).get(0);
            equal(12L, number(first.getId()).longValue(), "both near ranks first");
            require(Math.abs(first.getScore() - (1 - 2 * Math.atan(.25) / Math.PI)) <= 1e-5,
                    "default normalized distance score");
            for (int i = 1; i < 3; i++) {
                require(first.getScore() > actual.getSearchResults().get(0).get(i).getScore(),
                        "normalized descending");
            }
        }
    }

    static CreateCollectionReq textDefinition(PlanFixture f) {
        CreateCollectionReq request = f.definition();
        request.getCollectionSchema().getFieldSchemaList().get(2).setEnableAnalyzer(true);
        request.getCollectionSchema().addField(SchemaDsl.sparseVecField("sparse"));
        request.getCollectionSchema().addFunction(SchemaDsl.bm25Function("text_bm25", "text", "sparse"));
        return request;
    }

    static void textParameters(PlanFixture f, double k1, double b, boolean isValid) throws Exception {
        try (PlanFixture ignored = f) {
            f.client.createCollection(textDefinition(f));
            f.isCreated = true;
            f.insert(Collections.singletonList(row(14, "B", "quartz index", 3, 1)), null);
            f.index(IndexParam.MetricType.L2);
            Map<String, Object> parameters = new LinkedHashMap<>();
            parameters.put("bm25_k1", k1);
            parameters.put("bm25_b", b);
            CreateIndexReq index = SchemaDsl.createIndexReq(
                    f.name, SchemaDsl.bm25Index("sparse", "text_index", parameters));
            if (isValid) {
                f.client.createIndex(index);
                DescribeIndexResp description = f.client.describeIndex(
                        DescribeIndexReq.builder().collectionName(f.name).indexName("text_index").build());
                equal(1, description.getIndexDescriptions().size(), "BM25 index description");
                Map<?, ?> actual = description.getIndexDescriptions().get(0).getExtraParams();
                require(Math.abs(Double.parseDouble(String.valueOf(actual.get("bm25_k1"))) - k1) <= 1e-8,
                        "BM25 k1 metadata");
                require(Math.abs(Double.parseDouble(String.valueOf(actual.get("bm25_b"))) - b) <= 1e-8,
                        "BM25 b metadata");
                f.load();
                textKeys(f, "quartz", 14);
            } else {
                reject("T02.invalid-parameters", () -> f.client.createIndex(index));
                List<?> names = f.client.listIndexes(ListIndexesReq.builder().collectionName(f.name).build());
                require(!names.contains("text_index"), "invalid BM25 no residue");
            }
        }
    }

    static void textBoundary(PlanFixture f, String scenario) throws Exception {
        try (PlanFixture ignored = f) {
            f.client.createCollection(textDefinition(f));
            f.isCreated = true;
            f.insert(Collections.singletonList(row(14, "B", "quartz index", 3, 1)), null);
            f.index(IndexParam.MetricType.L2);
            f.client.createIndex(SchemaDsl.createIndexReq(f.name, SchemaDsl.bm25Index("sparse", null, null)));
            f.load();
            if ("blank".equals(scenario)) {
                reject("T01.blank-text", () -> f.search(textRequest(f, "   ")));
            } else if ("write".equals(scenario)) {
                JsonObject illegal = row(99, "A", "illegal generated", 1, 0);
                illegal.add("sparse", JsonParser.parseString("{\"0\":1}"));
                reject("T01.explicit-generated-write",
                        () -> f.insert(Collections.singletonList(illegal), null));
            } else {
                reject("T01.explicit-generated-projection",
                        () -> f.query(f.client,
                                f.queryRequest("id > 0").outputFields(Arrays.asList("id", "sparse")).build()));
            }
            ids(f.rows("id > 0"), 14L);
            equal("quartz index", f.rows("id == 14").get(14L).get("text"), "source unchanged after boundary");
        }
    }

    static CreateCollectionReq legacyTextSchema(String name) {
        CreateCollectionReq.CollectionSchema schema =
                CreateCollectionReq.CollectionSchema.builder().enableDynamicField(false).build();
        schema.addField(SchemaDsl.int64Pk("custom_key"));
        schema.addField(SchemaDsl.varcharField("text", 1024, true));
        schema.addField(SchemaDsl.sparseVecField("sparse"));
        schema.addFunction(SchemaDsl.bm25Function("text_bm25", "text", "sparse"));
        return CreateCollectionReq.builder()
                .collectionName(name)
                .collectionSchema(schema)
                .consistencyLevel(ConsistencyLevel.STRONG)
                .build();
    }

    static JsonObject legacyTextRow(long key, String text) {
        JsonObject row = new JsonObject();
        row.addProperty("custom_key", key);
        row.addProperty("text", text);
        return row;
    }

    static void verifyAsyncHybrid(PlanFixture f, HybridSearchReq requestRrf, AnnSearchReq first) throws Exception {
        SearchResp syncMulti = hybrid(f, requestRrf);
        SearchResp futureMulti =
                f.client.hybridSearchAsync(requestRrf).get(30, TimeUnit.SECONDS);
        equal(
                new Gson().toJsonTree(syncMulti),
                new Gson().toJsonTree(futureMulti),
                "hybrid Future complete DTO");
        hits(futureMulti, new long[] {12, 11}, new double[] {1D / 62 + 1D / 61, 1D / 61});
        for (SearchResp.SearchResult hit : futureMulti.getSearchResults().get(0)) {
            equal(Collections.singletonMap("text", "route-" + hit.getId()),
                    hit.getEntity(),
                    "hybrid independent projection");
        }
        AnnSearchReq mismatched = AnnSearchReq.builder().vectorFieldName("b").vectors(Arrays.asList(
                                        new FloatVec(Arrays.asList(1F, 0F)),
                                        new FloatVec(Arrays.asList(0F, 1F)))).limit(2).build();
        reject(
                () ->
                        hybrid(f,
                                HybridSearchReq.builder().collectionName(f.name)
                                        .consistencyLevel(ConsistencyLevel.STRONG)
                                        .searchRequests(Arrays.asList(first, mismatched)).limit(2).build()));
        requestRrf.setLimit(1);
        hits(hybrid(f, requestRrf), new long[] {12}, new double[] {1D / 62 + 1D / 61});
        SearchResp async =
                f.client.hybridSearchAsync(requestRrf).get(30, TimeUnit.SECONDS);
        hits(async, new long[] {12}, new double[] {1D / 62 + 1D / 61});
        equal("route-12",
                async.getSearchResults().get(0).get(0).getEntity().get("text"),
                "async hybrid projection");
    }

    static void verifyTextPartitions(PlanFixture f) throws Exception {
        SchemaDsl.release(f.client, f.name);
        f.client.loadPartitions(LoadPartitionsReq.builder().collectionName(f.name)
                .partitionNames(Collections.singletonList("p1")).build());
        textKeys(f, "amber", 13);
        f.observe("SP02.loaded-partitions", Collections.singletonList("p1"));
        SearchReq grouped = textRequest(f, "amber");
        grouped.setGroupByFieldName("grp");
        reject("T03.group", () -> f.search(grouped));
        SearchReq ranged = textRequest(f, "amber");
        ranged.setSearchParams(Collections.singletonMap("radius", 0));
        reject("T03.range", () -> f.search(ranged));
        SearchReq released = textRequest(f, "amber");
        released.setPartitionNames(Collections.singletonList("_default"));
        reject(() -> f.search(released));
        f.client.delete(DeleteReq.builder().collectionName(f.name).partitionName("p1")
                .ids(Collections.singletonList(14L)).build());
        textKeys(f, "saffron");
    }

    static void verifyHybridBoundaries(PlanFixture f, AnnSearchReq first, AnnSearchReq second) throws Exception {
        HybridSearchReq wrongWeights = SchemaDsl.weightedHybrid(
                f.name, Arrays.asList(first, second), Collections.singletonList(1F), 2);
        reject(() -> hybrid(f, wrongWeights));
        AnnSearchReq empty = route("v", new FloatVec(Arrays.asList(1F, 0F)), "id < 0");
        SearchResp one = hybrid(f, SchemaDsl.rrfHybrid(f.name, Arrays.asList(empty, second), 2, null));
        hits(one, new long[] {12, 13}, new double[] {1D / 61, 1D / 62});
        hits(hybrid(f, SchemaDsl.rrfHybrid(f.name, Arrays.asList(empty, empty), 2, null)),
                new long[] {}, new double[] {});
    }

    static void verifyTextFusion(PlanFixture f) throws Exception {
        List<AnnSearchReq> routes = Arrays.asList(
                SchemaDsl.annSearch("v", Collections.singletonList(new FloatVec(Arrays.asList(1F, 0F))), 4, null),
                SchemaDsl.annSearch("sparse", Collections.singletonList(new EmbeddedText("saffron")), 4, null));
        SearchResp fused = hybrid(f, SchemaDsl.rrfHybrid(
                f.name, routes, 4, Collections.singletonList("text")));
        hits(fused,
                new long[] {14, 11, 12, 13},
                new double[] {1D / 64 + 1D / 61, 1D / 61, 1D / 62, 1D / 63});
        for (SearchResp.SearchResult hit : fused.getSearchResults().get(0)) {
            long id = number(hit.getId()).longValue();
            String source = id == 14 ? "saffron index" : PlanFixture.text(expected(id, "text"));
            equal(Collections.singletonMap("text", source),
                    hit.getEntity(),
                    "fusion source text projection");
        }
        f.observe("SP02.fused-after-update", fused);
    }

    static void prepareHybrid(PlanFixture f) throws Exception {
        createTwoVectorCollection(f, IndexParam.MetricType.IP);
        List<JsonObject> rows = new ArrayList<>();
        int[] a = {3, 2, 1};
        int[] b = {1, 3, 2};
        for (int i = 0; i < 3; i++) {
            JsonObject r = row(11 + i, "A", "route-" + (11 + i), a[i], 0);
            r.add("b", JsonParser.parseString("[" + b[i] + ",0]"));
            rows.add(r);
        }
        f.insert(rows, null);
    }

    private static void createTwoVectorCollection(PlanFixture f, IndexParam.MetricType metric) throws Exception {
        CreateCollectionReq request = f.definition();
        request.getCollectionSchema().addField(SchemaDsl.floatVecField("b", 2));
        f.client.createCollection(request);
        f.isCreated = true;
        f.client.createIndex(SchemaDsl.createIndexReq(
                f.name, SchemaDsl.flatIndex("v", metric), SchemaDsl.flatIndex("b", metric)));
        f.load();
    }
}
