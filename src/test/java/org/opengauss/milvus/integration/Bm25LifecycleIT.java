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
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import com.google.gson.JsonObject;

import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.DescribeCollectionReq;
import io.milvus.v2.service.collection.request.DropCollectionFieldReq;
import io.milvus.v2.service.index.request.DropIndexReq;
import io.milvus.v2.service.partition.request.CreatePartitionReq;
import io.milvus.v2.service.partition.request.DropPartitionReq;
import io.milvus.v2.service.partition.request.ReleasePartitionsReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.UpsertReq;
import io.milvus.v2.service.vector.request.data.EmbeddedText;
import io.milvus.v2.service.vector.response.QueryResp;
import io.milvus.v2.service.vector.response.SearchResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;

import java.sql.Connection;
import java.sql.SQLException;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Checks corpus-local scoring, schema evolution and cross-client publication on real connections.
 *
 * @since 0.1.0
 */
public class Bm25LifecycleIT {
    private static final List<String> SETTINGS =
            Arrays.asList(
                    "bm25_k1",
                    "bm25_b",
                    "enable_bm25_taat",
                    "enable_bm25_global_idf",
                    "enable_seqscan");

    @Test
    public void coefficientsAreLocalAndRestoredAfterSuccessAndFailure() throws Exception {
        AtomicReference<Map<String, String>> active = new AtomicReference<>();
        SearchSqlTrace trace = new SearchSqlTrace(connection -> observe(connection, active));
        String name = "bm25_settings";
        try (OpenGaussMilvusClient client = TestConnections.client(trace)) {
            Bm25IT.prepare(client, name);
            Map<String, String> baseline = settingsAfterCall(trace);
            replaceCoefficients(client, name);
            for (SearchResp.SearchResult hit : Bm25IT.hits(client, name)) {
                assertEquals(Math.log(1.6D), hit.getScore().doubleValue(), 0.00001D);
            }
            assertEquals(2D, Double.parseDouble(active.get().get("bm25_k1")), 0D);
            assertEquals(0D, Double.parseDouble(active.get().get("bm25_b")), 0D);
            assertEquals("off", active.get().get("enable_bm25_global_idf"));
            assertEquals(baseline, settingsAfterCall(trace));
            SearchReq invalid =
                    SearchReq.builder()
                            .collectionName(name)
                            .annsField("sparse")
                            .data(
                                    Arrays.asList(
                                            new EmbeddedText("database"), new EmbeddedText(" ")))
                            .build();
            assertThrows(OpenGaussMilvusException.class, () -> client.search(invalid));
            assertEquals(baseline, settingsAfterCall(trace));
        }
    }

    @Test
    public void anotherCorpusAndAnIndependentClientDoNotChangeScores() {
        try (OpenGaussMilvusClient first = IntegrationSupport.client();
                OpenGaussMilvusClient second = IntegrationSupport.client()) {
            Bm25IT.prepare(first, "bm25_local_first");
            Bm25IT.prepare(second, "bm25_local_second");
            second.insert(
                    InsertReq.builder()
                            .collectionName("bm25_local_second")
                            .data(Collections.singletonList(FusionCases.legacyTextRow(4L, "database")))
                            .build());
            Bm25IT.assertScores(first, "bm25_local_first");
            Bm25IT.assertScores(second, "bm25_local_first");
            assertEquals(4L, Bm25IT.hits(second, "bm25_local_second").get(0).getId());
        }
    }

    @Test
    public void droppingAnUnloadedPartitionRebuildsTheWholeLiveCorpus() {
        String name = "bm25_partition";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            Bm25IT.prepare(client, name);
            String part = "archive";
            client.createPartition(CreatePartitionReq.builder().collectionName(name).partitionName(part).build());
            client.insert(InsertReq.builder().collectionName(name).partitionName(part)
                    .data(Collections.singletonList(FusionCases.legacyTextRow(4L, "database"))).build());
            client.releasePartitions(ReleasePartitionsReq.builder().collectionName(name)
                    .partitionNames(Collections.singletonList(part)).build());
            client.dropPartition(DropPartitionReq.builder().collectionName(name).partitionName(part).build());
            Bm25IT.assertScores(client, name);
        }
    }

    @Test
    public void rejectedFieldDropsPreserveFunctionInputsAndScores() {
        String name = "bm25_fields";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            Bm25IT.prepare(client, name);
            for (String protectedField : Arrays.asList("text", "sparse")) {
                DropCollectionFieldReq dropReq = DropCollectionFieldReq.builder()
                        .collectionName(name).fieldName(protectedField).build();
                assertThrows(OpenGaussMilvusException.class, () -> client.dropCollectionField(dropReq));
            }
            CreateCollectionReq.CollectionSchema schema = client.describeCollection(
                    DescribeCollectionReq.builder().collectionName(name).build()).getCollectionSchema();
            assertEquals("text", schema.getField("text").getName());
            assertEquals("sparse", schema.getField("sparse").getName());
            assertEquals(Collections.singletonList("text"), schema.getFunctionList().get(0).getInputFieldNames());
            assertEquals("database transaction", Bm25IT.hits(client, name).get(0).getEntity().get("text"));
            Bm25IT.assertScores(client, name);
        }
    }

    @Test
    public void emptyTextAndNullTextRemainReadableWithoutSyntheticSparseValues() {
        String name = "bm25_nullable_text";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            CreateCollectionReq request = FusionCases.legacyTextSchema(name);
            request.getCollectionSchema().getField("text").setIsNullable(true);
            client.createCollection(request);
            JsonObject missing = new JsonObject();
            missing.addProperty("custom_key", 2L);
            client.insert(InsertReq.builder().collectionName(name)
                    .data(Arrays.asList(FusionCases.legacyTextRow(1L, ""), missing)).build());
            client.createIndex(SchemaDsl.createIndexReq(name, SchemaDsl.bm25Index("sparse", null, null)));
            SchemaDsl.load(client, name);
            assertTrue(Bm25IT.hits(client, name).isEmpty());
            List<QueryResp.QueryResult> rows = client.query(QueryReq.builder().collectionName(name)
                    .limit(3).outputFields(Collections.singletonList("*")).build()).getQueryResults();
            assertEquals(2, rows.size());
            for (QueryResp.QueryResult row : rows) {
                assertTrue(!row.getEntity().containsKey("sparse"));
            }
        }
    }

    @Test
    public void anotherClientWaitsUntilARebuiltCorpusIsCommitted() throws Exception {
        String name = "bm25_publish";
        SearchSqlTrace trace = new SearchSqlTrace();
        CountDownLatch reached = new CountDownLatch(1);
        CountDownLatch release = new CountDownLatch(1);
        AtomicBoolean isArmed = new AtomicBoolean();
        ExecutorService workers =
                new ThreadPoolExecutor(
                        2, 2, 0L, TimeUnit.MILLISECONDS, new ArrayBlockingQueue<>(2));
        try (OpenGaussMilvusClient writer = TestConnections.client(trace);
                OpenGaussMilvusClient reader = IntegrationSupport.client()) {
            Bm25IT.prepare(writer, name);
            delayCommit(trace, reached, release, isArmed);
            isArmed.set(true);
            Future<?> writing =
                    workers.submit(
                            () ->
                                    writer.upsert(
                                            UpsertReq.builder()
                                                    .collectionName(name)
                                                    .data(
                                                            Collections.singletonList(
                                                                    FusionCases.legacyTextRow(
                                                                            2L, "changed")))
                                                    .build()));
            try {
                assertTrue(reached.await(5, TimeUnit.SECONDS));
                Future<List<SearchResp.SearchResult>> reading =
                        workers.submit(() -> Bm25IT.hits(reader, name));
                assertThrows(TimeoutException.class, () -> reading.get(100, TimeUnit.MILLISECONDS));
                release.countDown();
                writing.get(5, TimeUnit.SECONDS);
                assertEquals(1L, reading.get(5, TimeUnit.SECONDS).get(0).getId());
            } finally {
                release.countDown();
            }
        } finally {
            workers.shutdownNow();
            assertTrue(workers.awaitTermination(5, TimeUnit.SECONDS));
        }
    }

    @Test
    public void partialTextUpdatesRetireOldTermsAndRebuildScores() {
        String name = "bm25_partial_text";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            Bm25IT.prepare(client, name);
            partialTextUpsert(client, name, 2L, "changed");
            assertEquals(1, Bm25IT.hits(client, name).size());
            assertEquals(1L, Bm25IT.hits(client, name).get(0).getId());
            partialTextUpsert(client, name, 2L, "database transaction");
            Bm25IT.assertScores(client, name);
        }
    }

    private static void partialTextUpsert(OpenGaussMilvusClient client, String name, long id, String text) {
        client.upsert(UpsertReq.builder()
                .collectionName(name)
                .partialUpdate(true)
                .data(Collections.singletonList(FusionCases.legacyTextRow(id, text)))
                .build());
    }

    private static Map<String, String> settingsAfterCall(SearchSqlTrace trace) throws SQLException {
        Map<String, String> values = new LinkedHashMap<>();
        for (String name : SETTINGS) {
            values.put(name, trace.settingAfterCall(name));
        }
        return values;
    }

    private static void observe(
            Connection connection, AtomicReference<Map<String, String>> active) {
        try {
            Map<String, String> values = new LinkedHashMap<>();
            for (String name : SETTINGS) {
                values.put(name, SearchSqlTrace.setting(connection, name));
            }
            active.set(values);
        } catch (SQLException failure) {
            throw new IllegalStateException(failure);
        }
    }

    private static void replaceCoefficients(OpenGaussMilvusClient client, String name) {
        SchemaDsl.release(client, name);
        client.dropIndex(DropIndexReq.builder().collectionName(name).indexName("text_index").build());
        Map<String, Object> coefficients = new LinkedHashMap<>();
        coefficients.put("bm25_k1", "2");
        coefficients.put("bm25_b", "0");
        client.createIndex(SchemaDsl.createIndexReq(name,
                SchemaDsl.bm25Index("sparse", "text_index", coefficients)));
        SchemaDsl.load(client, name);
    }

    private static void delayCommit(
            SearchSqlTrace trace,
            CountDownLatch reached,
            CountDownLatch release,
            AtomicBoolean isArmed) {
        trace.beforeCommit(
                connection -> {
                    if (isArmed.compareAndSet(true, false)) {
                        reached.countDown();
                        try {
                            if (!release.await(5, TimeUnit.SECONDS)) {
                                throw new SQLException("Timed out waiting for the test release");
                            }
                        } catch (InterruptedException failure) {
                            Thread.currentThread().interrupt();
                            throw new SQLException("Interrupted test release", failure);
                        }
                    }
                });
    }
}
