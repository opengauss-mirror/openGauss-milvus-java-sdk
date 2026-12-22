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
import static org.junit.Assert.fail;

import com.google.gson.JsonObject;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.GetCollectionStatsReq;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryIteratorReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.response.GetResp;
import io.milvus.v2.service.vector.response.QueryResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.iterator.OpenGaussQueryIterator;
import org.opengauss.milvus.schema.SchemaTest;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Real openGauss primary-key reads, projection, physical counts and version visibility.
 *
 * @since 0.1.0
 */
public class QueryIT {
    @Test
    public void getRejectsRawPartitionOverflowAndInvalidNamesBeforeSql() throws Exception {
        SearchSqlTrace trace = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(trace)) {
            AtomicInteger statements = new AtomicInteger();
            trace.beforePrepare((connection, command) -> statements.incrementAndGet());
            List<GetReq> invalid = Arrays.asList(
                    GetReq.builder().collectionName("not_created")
                            .ids(Collections.<Object>singletonList(1L))
                            .partitionNames(Collections.nCopies(1025, "same")).build(),
                    GetReq.builder().collectionName("not_created")
                            .ids(Collections.<Object>singletonList(1L)).partitionName("same")
                            .partitionNames(Collections.nCopies(1024, "same")).build(),
                    GetReq.builder().collectionName("not_created")
                            .ids(Collections.<Object>singletonList(1L))
                            .partitionNames(Collections.<String>singletonList(null)).build(),
                    GetReq.builder().collectionName("not_created")
                            .ids(Collections.<Object>singletonList(1L)).partitionName("bad name").build(),
                    GetReq.builder().collectionName("not_created")
                            .ids(Collections.<Object>singletonList(1L)).skipRls(true).build());
            for (GetReq request : invalid) {
                OpenGaussMilvusException synchronous = assertThrows(
                        OpenGaussMilvusException.class, () -> client.get(request));
                assertEquals("not_started", synchronous.getCommitOutcome());
                ExecutionException asynchronous = assertThrows(ExecutionException.class,
                        () -> client.getAsync(request).get(5, TimeUnit.SECONDS));
                assertTrue(asynchronous.getCause() instanceof OpenGaussMilvusException);
                assertEquals(0, statements.get());
            }
        }
    }

    @Test
    public void getAndAsyncGetKeepIdsProjectionAndPartitionBoundary() throws Exception {
        String name = "get_service_values";
        long exactId = 9007199254740993L;
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            CreateCollectionReq schema = SchemaTest.request(name, DataType.Int64, false);
            schema.getCollectionSchema().setEnableDynamicField(true);
            client.createCollection(schema);
            JsonObject row = InsertIT.row(exactId, "preserved");
            row.addProperty("dynamic_label", "dynamic");
            client.insert(InsertReq.builder().collectionName(name)
                    .data(Collections.singletonList(row)).build());
            load(client, name);
            GetReq request = GetReq.builder().collectionName(name)
                    .ids(Collections.<Object>singletonList(exactId)).partitionName("_default")
                    .partitionNames(Collections.nCopies(1023, "_default")).build();
            Map<String, Object> all = client.get(request).getQueryResults().get(0).getEntity();
            assertEquals(Long.valueOf(exactId), all.get("custom_key"));
            assertEquals("preserved", all.get("title"));
            assertEquals("dynamic", all.get("dynamic_label"));
            assertTrue(all.containsKey("embedding"));
            assertEquals(all, client.getAsync(request).get(5, TimeUnit.SECONDS)
                    .getQueryResults().get(0).getEntity());
            assertEquals(1023, request.getPartitionNames().size());
            List<Object> boundary = Collections.nCopies(10000, exactId);
            assertEquals(1, client.get(GetReq.builder().collectionName(name).ids(boundary).build())
                    .getQueryResults().size());
            assertEquals(1, client.query(QueryReq.builder().collectionName(name).ids(boundary).build())
                    .getQueryResults().size());
            assertThrows(OpenGaussMilvusException.class, () -> client.query(QueryReq.builder()
                    .collectionName(name).ids(Collections.nCopies(10001, exactId)).build()));
            org.junit.Assert.assertNull(request.getOutputFields());

            request.setOutputFields(Collections.emptyList());
            Map<String, Object> keyOnly = Collections.<String, Object>singletonMap("custom_key", exactId);
            assertEquals(keyOnly, client.get(request).getQueryResults().get(0).getEntity());
            assertEquals(keyOnly, client.getAsync(request).get(5, TimeUnit.SECONDS)
                    .getQueryResults().get(0).getEntity());

            for (List<Object> ids : Arrays.asList(null, Collections.<Object>emptyList())) {
                GetReq empty = GetReq.builder().collectionName("not_created").ids(ids).build();
                GetResp sync = client.get(empty);
                GetResp async = client.getAsync(empty).get(5, TimeUnit.SECONDS);
                assertTrue(sync.getQueryResults().isEmpty());
                assertTrue(async.getQueryResults().isEmpty());
                assertEquals(Long.valueOf(0L), sync.getCost());
                assertEquals(sync.getCost(), async.getCost());
            }
        }
    }

    @Test
    public void queryAndIteratorsReturnLatestMatchingVersion() throws Exception {
        String name = "query_matching_versions";
        String filter = "title != 'rejected'";
        List<String> fields = Collections.singletonList("title");
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            client.insert(InsertReq.builder().collectionName(name)
                    .data(Arrays.asList(InsertIT.row(42, "first"), InsertIT.row(42, "matched"))).build());
            client.insert(InsertReq.builder().collectionName(name)
                    .data(Collections.singletonList(InsertIT.row(42, "rejected"))).build());
            load(client, name);

            QueryReq request = QueryReq.builder().collectionName(name).outputFields(fields).limit(10).build();
            assertEquals("rejected", client.query(request).getQueryResults().get(0).getEntity().get("title"));
            request.setFilter(filter);
            List<QueryResp.QueryResult> rows = client.query(request).getQueryResults();
            assertEquals(1, rows.size());
            assertEquals("matched", rows.get(0).getEntity().get("title"));
            for (long limit : new long[] {10L, -1L}) {
                try (OpenGaussQueryIterator iterator = client.queryIterator(QueryIteratorReq.builder()
                        .collectionName(name).expr(filter).outputFields(fields).batchSize(1).limit(limit).build())) {
                    assertEquals("matched", iterator.next().get(0).get("title"));
                    assertTrue(iterator.next().isEmpty());
                }
            }
        }
    }

    @Test
    public void unloadedPrimaryKeyReadIsRejectedAndStatsStayPhysical() throws Exception {
        String name = "read_versions";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            client.insert(
                    InsertReq.builder()
                            .collectionName(name)
                            .data(
                                    Arrays.asList(
                                            InsertIT.row(9007199254740993L, "old"),
                                            InsertIT.row(9007199254740993L, "new")))
                            .build());
            try {
                client.get(
                        GetReq.builder()
                                .collectionName(name)
                                .ids(Collections.<Object>singletonList(9007199254740993L))
                                .build());
                fail("unloaded query must fail");
            } catch (OpenGaussMilvusException expected) {
                assertEquals("not_started", expected.getCommitOutcome());
            }
            assertEquals(2L, client.getCollectionStats(
                    GetCollectionStatsReq.builder().collectionName(name).build())
                    .getNumOfEntities().longValue());
        }
    }

    @Test
    public void rawStringIdsRemainBoundAndEmptyIdsNeverReadAllRows() throws Exception {
        String name = "read_strings";
        String key = "one'\\; DROP TABLE data --";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            client.createCollection(SchemaTest.request(name, DataType.VarChar, false));
            JsonObject entity = InsertIT.row(1, "中文");
            entity.addProperty("custom_key", key);
            client.insert(
                    InsertReq.builder()
                            .collectionName(name)
                            .data(Collections.singletonList(entity))
                            .build());
            load(client, name);
            GetResp result =
                    client.get(
                            GetReq.builder()
                                    .collectionName(name)
                                    .ids(Collections.<Object>singletonList(key))
                                    .build());
            assertEquals(key, result.getQueryResults().get(0).getEntity().get("custom_key"));
            QueryReq boundary = QueryReq.builder().collectionName(name).ids(Collections.nCopies(1000, key))
                    .filter("custom_key in {keys}")
                    .filterTemplateValues(Collections.singletonMap("keys", Collections.nCopies(9000, key))).build();
            assertEquals(1, client.query(boundary).getQueryResults().size());
            boundary.setIds(Collections.nCopies(1001, key));
            assertThrows(OpenGaussMilvusException.class, () -> client.query(boundary));
            assertTrue(
                    client.get(
                                    GetReq.builder()
                                            .collectionName(name)
                                            .ids(Collections.emptyList())
                                            .build())
                            .getQueryResults()
                            .isEmpty());
            assertTrue(
                    client.query(
                                    QueryReq.builder()
                                            .collectionName(name)
                                            .ids(Collections.emptyList())
                                            .build())
                            .getQueryResults()
                            .isEmpty());
            assertEquals(
                    1,
                    client.query(QueryReq.builder().collectionName(name).limit(1).build())
                            .getQueryResults()
                            .size());
        }
    }

    /**
     * Registers one exact vector field and enables query availability.
     *
     * @param client the connected client
     * @param name the logical resource name or configuration key
     */
    public static void load(OpenGaussMilvusClient client, String name) {
        client.createIndex(
                CreateIndexReq.builder()
                        .collectionName(name)
                        .indexParams(
                                Collections.singletonList(
                                        IndexParam.builder()
                                                .fieldName("embedding")
                                                .indexType(IndexParam.IndexType.FLAT)
                                                .metricType(IndexParam.MetricType.L2)
                                                .build()))
                        .build());
        client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
    }
}
