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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.GetCollectionStatsReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.UpsertReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.Statement;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

/**
 * Real partial-update rollback and serialized read-merge-write regression.
 *
 * @since 0.1.0
 */
public class PartialIT {
    @Test
    public void changingADeclaredFieldPreservesExactExistingDynamicJson() throws Exception {
        String name = "partial_dynamic_precision";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            prepare(client, name, false, true);
            JsonObject original = row(2L, "original", "[1,2]");
            original.add("precise", JsonParser.parseString("0.1234567890123456789012345678"));
            original.add("tiny", JsonParser.parseString("0.00000000000000001234567890123456789"));
            original.add("int_max", JsonParser.parseString("9223372036854775807"));
            original.add("nested", JsonParser.parseString("{\"v\":[1.1234567890123456789,null]}"));
            original.add("explicit_null", com.google.gson.JsonNull.INSTANCE);
            client.insert(InsertReq.builder().collectionName(name)
                    .data(Collections.singletonList(original)).build());
            String visible = "SELECT \"_og_dynamic\"::text FROM \"" + InsertIT.physical(name)
                    + "\" WHERE f100=2 ORDER BY \"_og_row_id\" DESC LIMIT 1";
            String before = dynamic(sql, visible);
            client.upsert(request(name, Collections.singletonList(patch(2L, "new"))));
            assertEquals(before, dynamic(sql, visible));
            assertEquals(1, client.query(io.milvus.v2.service.vector.request.QueryReq.builder()
                    .collectionName(name).filter("precise == 0.1234567890123456789012345678")
                    .outputFields(Collections.singletonList("title")).build()).getQueryResults().size());
        }
    }

    @Test
    public void cyclicUpsertFailsAtTheJsonBudgetWithoutRetiringAnEarlierRow() {
        String name = "partial_json_cycle";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            prepare(client, name, false, true);
            JsonObject invalid = row(2L, "second", "[1,2]");
            invalid.add("cycle", invalid);
            List<JsonObject> updates = Arrays.asList(row(1L, "mustStayOld", "[1,2]"), invalid);
            for (boolean isPartial : new boolean[] {false, true}) {
                assertThrows(OpenGaussMilvusException.class, () -> client.upsert(UpsertReq.builder()
                        .collectionName(name).data(updates).partialUpdate(isPartial).build()));
                assertEquals("old", entity(client, name, 1L).get("title"));
            }
        }
    }

    private static String dynamic(Statement sql, String query) throws Exception {
        try (java.sql.ResultSet rows = sql.executeQuery(query)) {
            org.junit.Assert.assertTrue(rows.next());
            return rows.getString(1);
        }
    }

    @Test
    public void secondPartialSqlFailureRestoresEveryOriginalVersion() throws Exception {
        String name = "partial_sql_rollback";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            prepare(client, name, false);
            client.insert(
                    InsertReq.builder()
                            .collectionName(name)
                            .data(Collections.singletonList(row(2L, "second", "[1,2]")))
                            .build());
            sql.execute(
                    "ALTER TABLE \""
                            + InsertIT.physical(name)
                            + "\" ADD CONSTRAINT reject_partial CHECK(f102 <> 'reject')");
            List<JsonObject> patches = Arrays.asList(patch(1L, "updated"), patch(2L, "reject"));
            String before = patches.toString();
            OpenGaussMilvusException failure =
                    assertThrows(
                            OpenGaussMilvusException.class,
                            () -> client.upsert(request(name, patches)));
            assertEquals("23514", failure.getSqlState());
            assertEquals("rolled_back", failure.getCommitOutcome());
            assertEquals(before, patches.toString());
            assertEquals("old", entity(client, name, 1L).get("title"));
            assertEquals("second", entity(client, name, 2L).get("title"));
            assertEquals(
                    2L,
                    client.getCollectionStats(
                                    GetCollectionStatsReq.builder().collectionName(name).build())
                            .getNumOfEntities()
                            .longValue());
        }
    }

    @Test
    public void laterMergedArrayCapacityFailureDoesNotApplyEarlierPatch() {
        String name = "partial_capacity_rollback";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            prepare(client, name, false);
            client.insert(
                    InsertReq.builder()
                            .collectionName(name)
                            .data(Collections.singletonList(row(2L, "second", "[1,2,3,4]")))
                            .build());
            JsonObject first = new JsonObject();
            first.addProperty("custom_key", 1L);
            first.add("numbers", JsonParser.parseString("[3]"));
            JsonObject second = new JsonObject();
            second.addProperty("custom_key", 2L);
            second.add("numbers", JsonParser.parseString("[5]"));
            UpsertReq request = request(name, Arrays.asList(first, second));
            request.setFieldOps(Collections.singletonList(append()));
            assertThrows(OpenGaussMilvusException.class, () -> client.upsert(request));
            assertEquals(Arrays.asList(1L, 2L), entity(client, name, 1L).get("numbers"));
            assertEquals(Arrays.asList(1L, 2L, 3L, 4L), entity(client, name, 2L).get("numbers"));
        }
    }

    @Test
    public void missingAutoIdTargetRejectsEvenACompleteEntityAndKeepsBatchAtomic() {
        String name = "partial_auto_missing";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            long existing = prepare(client, name, true);
            JsonObject first = row(existing, "mustRollback", "[3]");
            JsonObject missing = row(99999999L, "missing", "[3]");
            assertThrows(
                    OpenGaussMilvusException.class,
                    () -> client.upsert(request(name, Arrays.asList(first, missing))));
            assertEquals("old", entity(client, name, existing).get("title"));
            assertEquals(
                    1L,
                    client.getCollectionStats(
                                    GetCollectionStatsReq.builder().collectionName(name).build())
                            .getNumOfEntities()
                            .longValue());
        }
    }

    @Test
    public void concurrentIndependentFieldPatchesBothSurvive() throws Exception {
        String name = "partial_concurrent";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            prepare(client, name, false);
            race(name);
            Map<String, Object> actual = entity(client, name, 1L);
            assertEquals("concurrent", actual.get("title"));
            assertEquals(Arrays.asList(1L, 2L, 3L), actual.get("numbers"));
            assertEquals(
                    3L,
                    client.getCollectionStats(
                                    GetCollectionStatsReq.builder().collectionName(name).build())
                            .getNumOfEntities()
                            .longValue());
        }
    }

    private static void race(String name) throws Exception {
        ExecutorService workers =
                new java.util.concurrent.ThreadPoolExecutor(
                        2,
                        2,
                        0L,
                        TimeUnit.MILLISECONDS,
                        new java.util.concurrent.ArrayBlockingQueue<Runnable>(2),
                        new java.util.concurrent.ThreadPoolExecutor.AbortPolicy());
        CountDownLatch ready = new CountDownLatch(2);
        CountDownLatch start = new CountDownLatch(1);
        try {
            Future<Long> title = workers.submit(() -> apply(name, false, ready, start));
            Future<Long> array = workers.submit(() -> apply(name, true, ready, start));
            assertTrue(ready.await(15, TimeUnit.SECONDS));
            start.countDown();
            assertEquals(Long.valueOf(1L), title.get(30, TimeUnit.SECONDS));
            assertEquals(Long.valueOf(1L), array.get(30, TimeUnit.SECONDS));
        } finally {
            start.countDown();
            workers.shutdownNow();
            assertTrue(workers.awaitTermination(30, TimeUnit.SECONDS));
        }
    }

    private static long apply(
            String name, boolean hasArray, CountDownLatch ready, CountDownLatch start)
            throws Exception {
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            JsonObject patch = patch(1L, "concurrent");
            if (hasArray) {
                patch.remove("title");
                patch.add("numbers", JsonParser.parseString("[3]"));
            }
            UpsertReq request = request(name, Collections.singletonList(patch));
            if (hasArray) {
                request.setFieldOps(Collections.singletonList(append()));
            }
            ready.countDown();
            assertTrue(start.await(15, TimeUnit.SECONDS));
            return client.upsert(request).getUpsertCnt();
        }
    }

    private static long prepare(OpenGaussMilvusClient client, String name, boolean hasAutoId) {
        return prepare(client, name, hasAutoId, false);
    }

    private static long prepare(OpenGaussMilvusClient client, String name, boolean hasAutoId, boolean hasDynamic) {
        CreateCollectionReq request = SchemaTest.request(name, DataType.Int64, hasAutoId);
        request.getCollectionSchema().setEnableDynamicField(hasDynamic);
        request.getCollectionSchema()
                .addField(
                        AddFieldReq.builder()
                                .fieldName("numbers")
                                .dataType(DataType.Array)
                                .elementType(DataType.Int64)
                                .maxCapacity(4)
                                .isNullable(true)
                                .build());
        request.setIndexParams(
                Collections.singletonList(
                        IndexParam.builder()
                                .fieldName("embedding")
                                .indexType(IndexParam.IndexType.FLAT)
                                .metricType(IndexParam.MetricType.L2)
                                .build()));
        client.createCollection(request);
        JsonObject row = row(1L, "old", "[1,2]");
        if (hasAutoId) {
            row.remove("custom_key");
        }
        return Number.class
                .cast(
                        client.insert(
                                        InsertReq.builder()
                                                .collectionName(name)
                                                .data(Collections.singletonList(row))
                                                .build())
                                .getPrimaryKeys()
                                .get(0))
                .longValue();
    }

    private static JsonObject row(long key, String title, String numbers) {
        JsonObject row = InsertIT.row(key, title);
        row.add("numbers", JsonParser.parseString(numbers));
        return row;
    }

    private static JsonObject patch(long key, String title) {
        JsonObject result = new JsonObject();
        result.addProperty("custom_key", key);
        result.addProperty("title", title);
        return result;
    }

    private static UpsertReq request(String name, List<JsonObject> rows) {
        return UpsertReq.builder().collectionName(name).partialUpdate(true).data(rows).build();
    }

    private static UpsertReq.FieldPartialUpdateOp append() {
        return UpsertReq.FieldPartialUpdateOp.builder()
                .fieldName("numbers")
                .opType(UpsertReq.FieldPartialUpdateOp.OpType.ARRAY_APPEND)
                .build();
    }

    private static Map<String, Object> entity(OpenGaussMilvusClient client, String name, long key) {
        return client.query(
                        QueryReq.builder()
                                .collectionName(name)
                                .ids(Collections.<Object>singletonList(key))
                                .outputFields(Collections.singletonList("*"))
                                .build())
                .getQueryResults()
                .get(0)
                .getEntity();
    }
}
