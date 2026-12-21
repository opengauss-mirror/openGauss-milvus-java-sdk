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

import org.opengauss.milvus.TestConnections;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;

import com.google.gson.JsonObject;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.index.request.DescribeIndexReq;
import io.milvus.v2.service.vector.request.HybridSearchReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.ranker.WeightedRanker;
import io.milvus.v2.service.vector.response.SearchResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;

import java.sql.Connection;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Exercises shared real SQL views, preflight, native settings and bounded candidate consumption.
 *
 * @since 0.1.0
 */
public class HybridIT {
    @Test
    public void everyRouteKeepsOneViewAcrossAConcurrentExternalUpdate() throws Exception {
        String name = "hybrid_one_view";
        SearchSqlTrace trace = new SearchSqlTrace();
        AtomicInteger fetches = new AtomicInteger();
        try (OpenGaussMilvusClient client = TestConnections.client(trace);
                Connection observer = IntegrationSupport.observer();
                Statement update = observer.createStatement()) {
            dense(client, name, IndexParam.IndexType.FLAT);
            String table = InsertIT.physical(name);
            insertAdditionalDenseRows(client, name);
            HybridSearchReq expanded = request(name).build();
            expanded.getSearchRequests().forEach(route -> route.setLimit(40));
            trace.beforeExecuteFetch(
                    connection -> {
                        if (fetches.incrementAndGet() == 2) {
                            update.execute(
                                    "UPDATE \""
                                            + table
                                            + "\" SET f102='[999,0,0]'::vector(3) WHERE f100=4");
                        }
                    });
            SearchResp.SearchResult first =
                    client.hybridSearch(expanded).getSearchResults().get(0).get(0);
            // Default Weighted normalizes L2 with N(d)=1-2*atan(d)/pi, then sorts descending.
            // Key4 wins with distances (9,0); updating key4 makes key3 win with (4,1).
            assertEquals(4L, first.getId());
            assertEquals(0.2D * (1D - 2D * Math.atan(9D) / Math.PI) + 0.8D,
                    first.getScore().doubleValue(), 0.00001D);
            assertEquals(2, fetches.get());
            SearchResp.SearchResult next =
                    client.hybridSearch(request(name).build()).getSearchResults().get(0).get(0);
            assertEquals(3L, next.getId());
            assertEquals(0.2D * (1D - 2D * Math.atan(4D) / Math.PI) + 0.4D,
                    next.getScore().doubleValue(), 0.00001D);
            assertNoPortals(trace);
        }
    }

    @Test
    public void missingALaterPhysicalIndexFailsBeforeAnyCandidateFetch() throws Exception {
        String name = "hybrid_late_index";
        SearchSqlTrace trace = new SearchSqlTrace();
        AtomicInteger fetches = new AtomicInteger();
        try (OpenGaussMilvusClient client = TestConnections.client(trace);
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            dense(client, name, IndexParam.IndexType.HNSW);
            long id =
                    client.describeIndex(
                                    DescribeIndexReq.builder()
                                            .collectionName(name)
                                            .fieldName("dense_b")
                                            .build())
                            .getIndexDescriptions()
                            .get(0)
                            .getId();
            String physical;
            try (ResultSet row = sql.executeQuery("SELECT relname FROM pg_class WHERE oid=" + id)) {
                row.next();
                physical = row.getString(1);
            }
            sql.execute("COMMENT ON INDEX \"" + physical + "\" IS 'external replacement'");
            trace.beforeExecuteFetch(connection -> fetches.incrementAndGet());
            assertThrows(
                    OpenGaussMilvusException.class,
                    () -> client.hybridSearch(request(name).build()));
            assertEquals(0, fetches.get());
            assertNoPortals(trace);
        }
    }

    @Test
    public void aRealServerFailureClosesCandidatesAndRestoresLocalSettings() throws Exception {
        String name = "hybrid_native_rollback";
        SearchSqlTrace trace = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(trace)) {
            HybridFixtures.prepare(client, name);
            HybridSearchReq request =
                    HybridSearchReq.builder()
                            .collectionName(name)
                            .searchRequests(HybridFixtures.routes(false, ""))
                            .limit(3)
                            .ranker(
                                    WeightedRanker.builder()
                                            .weights(Arrays.asList(0.2F, 0.3F, 0.5F))
                                            .build())
                            .build();
            AtomicReference<String> active = new AtomicReference<>();
            String baseline = trace.settingAfterCall("enable_bm25_global_idf");
            trace.beforeExecuteFetch(
                    connection ->
                            active.set(
                                    SearchSqlTrace.setting(connection, "enable_bm25_global_idf")));
            assertEquals(2L, client.hybridSearch(request).getSearchResults().get(0).get(0).getId());
            assertEquals("off", active.get());
            assertEquals(baseline, trace.settingAfterCall("enable_bm25_global_idf"));
            AtomicInteger fetches = new AtomicInteger();
            trace.beforeExecuteFetch(
                    connection -> {
                        if (fetches.incrementAndGet() == 1) {
                            try (Statement fault = connection.createStatement()) {
                                fault.execute("SELECT 1/0");
                            }
                        }
                    });
            OpenGaussMilvusException failed =
                    assertThrows(
                            OpenGaussMilvusException.class, () -> client.hybridSearch(request));
            assertEquals("22012", failed.getSqlState());
            assertEquals("rolled_back", failed.getCommitOutcome());
            assertFalse(client.isClosed());
            assertEquals(baseline, trace.settingAfterCall("enable_bm25_global_idf"));
            assertNoPortals(trace);
            trace.beforeExecuteFetch(connection -> {});
            assertEquals(2L, client.hybridSearch(request).getSearchResults().get(0).get(0).getId());
        }
    }

    @Test
    public void largeProjectionsRemainSupportedAndReleasePortals() throws Exception {
        String name = "hybrid_payload";
        SearchSqlTrace trace = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(trace)) {
            CreateCollectionReq schema = MultiVectorIT.schema(name);
            schema.getCollectionSchema()
                    .addField(
                            AddFieldReq.builder()
                                    .fieldName("payload")
                                    .dataType(DataType.VarChar)
                                    .maxLength(65535)
                                    .build());
            client.createCollection(schema);
            String payload = String.join("", Collections.nCopies(65503, "x"));
            List<JsonObject> rows = new ArrayList<>();
            for (int key = 1; key <= 300; key++) {
                JsonObject row = MultiVectorIT.rows().get(0).deepCopy();
                row.addProperty("custom_key", key);
                row.addProperty("payload", payload);
                rows.add(row);
            }
            client.insert(InsertReq.builder().collectionName(name).data(rows).build());
            indexAndLoad(client, name, IndexParam.IndexType.FLAT);
            HybridSearchReq request =
                    request(name).outFields(Collections.singletonList("payload")).build();
            List<io.milvus.v2.service.vector.request.AnnSearchReq> routes =
                    request.getSearchRequests();
            routes.forEach(route -> route.setLimit(300));
            SearchResp.SearchResult hit = client.hybridSearch(request).getSearchResults().get(0).get(0);
            assertEquals(payload, hit.getEntity().get("payload"));
            assertNoPortals(trace);
            request.setOutFields(Collections.emptyList());
            assertEquals(1, client.hybridSearch(request).getSearchResults().get(0).size());
        }
    }

    private static HybridSearchReq.HybridSearchReqBuilder request(String name) {
        return HybridSearchReq.builder()
                .collectionName(name)
                .searchRequests(HybridFixtures.routes(false, "").subList(0, 2))
                .limit(1)
                .ranker(WeightedRanker.builder().weights(Arrays.asList(0.2F, 0.8F)).build());
    }

    private static void dense(
            OpenGaussMilvusClient client, String name, IndexParam.IndexType type) {
        client.createCollection(MultiVectorIT.schema(name));
        client.insert(InsertReq.builder().collectionName(name).data(MultiVectorIT.rows()).build());
        indexAndLoad(client, name, type);
    }

    private static void indexAndLoad(
            OpenGaussMilvusClient client, String name, IndexParam.IndexType type) {
        client.createIndex(
                CreateIndexReq.builder()
                        .collectionName(name)
                        .indexParams(
                                Arrays.asList(
                                        IndexParam.builder()
                                                .fieldName("dense_a")
                                                .indexType(type)
                                                .metricType(IndexParam.MetricType.L2)
                                                .build(),
                                        IndexParam.builder()
                                                .fieldName("dense_b")
                                                .indexType(type)
                                                .metricType(IndexParam.MetricType.L2)
                                                .build()))
                        .build());
        client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
    }

    private static void insertAdditionalDenseRows(OpenGaussMilvusClient client, String name) {
        List<JsonObject> extras = new ArrayList<>();
        for (int key = 10; key < 80; key++) {
            JsonObject row = MultiVectorIT.rows().get(0).deepCopy();
            row.addProperty("custom_key", key);
            row.add("dense_a", com.google.gson.JsonParser.parseString("[1000,0]"));
            row.add("dense_b", com.google.gson.JsonParser.parseString("[1000,0,0]"));
            extras.add(row);
        }
        client.insert(InsertReq.builder().collectionName(name).data(extras).build());
    }

    private static void assertNoPortals(SearchSqlTrace trace) throws Exception {
        Connection connection = trace.latestConnection();
        try (Statement sql = connection.createStatement();
                ResultSet rows =
                        sql.executeQuery(
                                "SELECT count(*) FROM pg_cursors WHERE name LIKE"
                                        + " '_og_mj_snapshot_%'")) {
            rows.next();
            assertEquals(0L, rows.getLong(1));
        } finally {
            connection.rollback();
        }
    }
}
