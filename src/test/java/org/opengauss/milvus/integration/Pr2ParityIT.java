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
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotEquals;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import com.google.gson.JsonNull;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import io.milvus.response.QueryResultsWrapper.RowRecord;
import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.exception.ErrorCode;
import io.milvus.v2.service.collection.request.AddCollectionFieldReq;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.AlterCollectionFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.DescribeCollectionReq;
import io.milvus.v2.service.collection.request.DropCollectionFieldReq;
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.collection.request.GetCollectionStatsReq;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.collection.request.ReleaseCollectionReq;
import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.partition.request.CreatePartitionReq;
import io.milvus.v2.service.vector.request.DeleteReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryIteratorReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.UpsertReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.DeleteResp;
import io.milvus.v2.service.vector.response.GetResp;
import io.milvus.v2.service.vector.response.InsertResp;
import io.milvus.v2.service.vector.response.QueryResp;
import io.milvus.v2.service.vector.response.SearchResp;
import io.milvus.v2.service.vector.response.UpsertResp;

import org.junit.Test;
import org.opengauss.milvus.JdbcConnectionConfig;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.TestConnections;
import org.opengauss.milvus.WriteOptions;
import org.opengauss.milvus.connection.JdbcDiagnostics;
import org.opengauss.milvus.iterator.OpenGaussQueryIterator;
import org.opengauss.milvus.schema.CatalogDefinitionCodecTest;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.SchemaTest;

import java.net.ServerSocket;
import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * End-to-end real openGauss tests for PR #2 parity features (Ticket 10).
 *
 * @since 0.1.0
 */
public class Pr2ParityIT {
    @Test
    public void emptyStringCopyBinaryAtDefaultThresholdRoundTrips() throws Exception {
        SearchSqlTrace trace = new SearchSqlTrace();
        AtomicInteger copyStages = IntegrationSupport.countCopyStages(trace);
        String name = "pr2_empty_copy_binary";
        int totalRows = 520;
        try (OpenGaussMilvusClient client = TestConnections.client(trace)) {
            CreateCollectionReq schema = SchemaTest.request(name, DataType.Int64, false);
            schema.getCollectionSchema().addField(AddFieldReq.builder()
                    .fieldName("opt").dataType(DataType.VarChar).maxLength(32).isNullable(true).build());
            client.createCollection(schema);

            List<Object> expectedKeys = new ArrayList<>(totalRows);
            List<JsonObject> rows = buildEmptyCopyRows(totalRows, expectedKeys);
            InsertResp inserted = client.insert(InsertReq.builder().collectionName(name).data(rows).build());
            assertEquals(totalRows, inserted.getInsertCnt());
            assertEquals(expectedKeys, inserted.getPrimaryKeys());
            assertEquals(1, copyStages.get());

            QueryIT.load(client, name);
            verifyEmptyCopySample(client, name);
            verifyEmptyCopyIterator(client, name, totalRows);
        }
    }

    private static List<JsonObject> buildEmptyCopyRows(int totalRows, List<Object> expectedKeys) {
        List<JsonObject> rows = new ArrayList<>(totalRows);
        for (int index = 0; index < totalRows; index++) {
            long id = index + 1L;
            JsonObject row = InsertIT.row(id, index % 2 == 0 ? "" : "val-" + index);
            if (index % 3 == 0) {
                row.add("opt", JsonNull.INSTANCE);
            } else if (index % 3 == 1) {
                row.addProperty("opt", "");
            } else {
                row.addProperty("opt", "opt-" + index);
            }
            rows.add(row);
            expectedKeys.add(id);
        }
        return rows;
    }

    private static void verifyEmptyCopySample(OpenGaussMilvusClient client, String name) {
        GetResp got = client.get(GetReq.builder()
                .collectionName(name)
                .ids(Arrays.<Object>asList(1L, 2L, 3L, 520L))
                .outputFields(Arrays.asList("title", "opt"))
                .build());
        Map<Long, Map<String, Object>> byId = new HashMap<>();
        for (QueryResp.QueryResult item : got.getQueryResults()) {
            byId.put(asLong(item.getEntity().get("custom_key")), item.getEntity());
        }
        for (int index : new int[] {0, 1, 2, 519}) {
            Map<String, Object> entity = byId.get(index + 1L);
            assertEmptyCopyRow(index, entity.get("title"), entity.get("opt"));
        }
    }

    private static void verifyEmptyCopyIterator(OpenGaussMilvusClient client, String name, int totalRows) {
        int seen = 0;
        try (OpenGaussQueryIterator iterator = client.queryIterator(QueryIteratorReq.builder()
                .collectionName(name)
                .limit(-1)
                .batchSize(100)
                .outputFields(Arrays.asList("title", "opt"))
                .build())) {
            while (true) {
                List<RowRecord> page = iterator.next();
                if (page.isEmpty()) {
                    break;
                }
                for (RowRecord record : page) {
                    int index = (int) (asLong(record.get("custom_key")) - 1L);
                    assertEmptyCopyRow(index, record.get("title"), record.get("opt"));
                }
                seen += page.size();
            }
        }
        assertEquals(totalRows, seen);
    }

    private static void assertEmptyCopyRow(int index, Object title, Object opt) {
        assertEquals(index % 2 == 0 ? "" : "val-" + index, title);
        if (index % 3 == 0) {
            assertNull(opt);
        } else if (index % 3 == 1) {
            assertEquals("", opt);
        } else {
            assertEquals("opt-" + index, opt);
        }
    }

    @Test
    public void multiRowBatchTextInsertPreservesOrderAndSplitsByCap() throws Exception {
        SearchSqlTrace trace = new SearchSqlTrace();
        AtomicInteger insertStatements = new AtomicInteger();
        AtomicInteger copyStages = new AtomicInteger();
        trace.beforePrepare((connection, sql) -> {
            if (sql.startsWith("INSERT INTO ") && !sql.contains("_og_milvus_")) {
                insertStatements.incrementAndGet();
            }
            if (sql.startsWith("CREATE TEMP TABLE _og_mj_copy_")) {
                copyStages.incrementAndGet();
            }
        });
        WriteOptions textOnly = new WriteOptions("off", 512, 4096, 262144, 100);
        try (OpenGaussMilvusClient client = TestConnections.client(trace, 30, textOnly)) {
            verifyBatchText1005Rows(client, insertStatements, copyStages);
            verifyBatchTextWideTable(client, insertStatements);
            verifyBatchTextAutoIdInt64(client, insertStatements);
        }
    }

    private static void verifyBatchText1005Rows(
            OpenGaussMilvusClient client, AtomicInteger insertStatements, AtomicInteger copyStages) {
        String name = "pr2_batch_text_1005";
        client.createCollection(SchemaTest.request(name, DataType.Int64, false));
        int totalRows = 1005;
        List<JsonObject> rows = new ArrayList<>(totalRows);
        List<Object> expected = new ArrayList<>(totalRows);
        for (int index = totalRows; index >= 1; index--) {
            rows.add(InsertIT.row(index, "row-" + index));
            expected.add((long) index);
        }
        insertStatements.set(0);
        InsertResp inserted = client.insert(InsertReq.builder().collectionName(name).data(rows).build());
        assertEquals(totalRows, inserted.getInsertCnt());
        assertEquals(expected, inserted.getPrimaryKeys());
        assertEquals(3, insertStatements.get());
        assertEquals(0, copyStages.get());
    }

    private static void verifyBatchTextWideTable(OpenGaussMilvusClient client, AtomicInteger insertStatements) {
        CreateCollectionReq.CollectionSchema wideSchema =
                CreateCollectionReq.CollectionSchema.builder().enableDynamicField(true).build();
        wideSchema.addField(AddFieldReq.builder()
                .fieldName("id").dataType(DataType.Int64).isPrimaryKey(true).build());
        for (int vec = 0; vec < 4; vec++) {
            wideSchema.addField(AddFieldReq.builder()
                    .fieldName("sp" + vec).dataType(DataType.SparseFloatVector).build());
        }
        for (int col = 0; col < 59; col++) {
            wideSchema.addField(AddFieldReq.builder()
                    .fieldName("c" + col).dataType(DataType.Int32).defaultValue(col).build());
        }
        String wideName = "pr2_batch_text_wide";
        client.createCollection(CreateCollectionReq.builder()
                .collectionName(wideName).collectionSchema(wideSchema).build());
        List<JsonObject> wideRows = new ArrayList<>(500);
        List<Object> wideExpected = new ArrayList<>(500);
        for (int index = 500; index >= 1; index--) {
            JsonObject row = new JsonObject();
            row.addProperty("id", index);
            for (int vec = 0; vec < 4; vec++) {
                JsonObject sparse = new JsonObject();
                sparse.addProperty(Integer.toString(vec + 1), 1.0f);
                row.add("sp" + vec, sparse);
            }
            wideRows.add(row);
            wideExpected.add((long) index);
        }
        insertStatements.set(0);
        InsertResp wideInserted = client.insert(
                InsertReq.builder().collectionName(wideName).data(wideRows).build());
        assertEquals(500, wideInserted.getInsertCnt());
        assertEquals(wideExpected, wideInserted.getPrimaryKeys());
        assertEquals(2, insertStatements.get());
    }

    private static void verifyBatchTextAutoIdInt64(OpenGaussMilvusClient client, AtomicInteger insertStatements) {
        String autoName = "pr2_batch_text_auto_int64";
        client.createCollection(SchemaTest.request(autoName, DataType.Int64, true));
        List<JsonObject> autoRows = new ArrayList<>(10);
        for (int index = 0; index < 10; index++) {
            JsonObject row = InsertIT.row(0L, "auto-" + index);
            row.remove("custom_key");
            autoRows.add(row);
        }
        insertStatements.set(0);
        InsertResp autoInserted = client.insert(
                InsertReq.builder().collectionName(autoName).data(autoRows).build());
        assertEquals(10, autoInserted.getInsertCnt());
        assertEquals(1, insertStatements.get());
        for (int index = 0; index < 10; index++) {
            assertEquals((long) (index + 1), asLong(autoInserted.getPrimaryKeys().get(index)));
        }
    }

    @Test
    public void varCharAutoIdLongShortExplicitMixedBinaryUpsertAndDrop() throws Exception {
        SearchSqlTrace trace = new SearchSqlTrace();
        AtomicInteger copyStages = IntegrationSupport.countCopyStages(trace);
        try (OpenGaussMilvusClient client = TestConnections.client(trace);
                Connection observer = IntegrationSupport.observer()) {
            verifyVarCharAutoIdLong(client, observer, copyStages);
            verifyVarCharAutoIdShortBase36(client, copyStages);
            verifyVarCharAutoIdOverflow(client);
        }
    }

    private static void verifyVarCharAutoIdLong(
            OpenGaussMilvusClient client, Connection observer, AtomicInteger copyStages) throws Exception {
        String name = "pr2_varchar_auto_long";
        CreateCollectionReq req = SchemaTest.request(name, DataType.VarChar, true);
        req.getCollectionSchema().getField("custom_key").setMaxLength(32);
        client.createCollection(req);
        QueryIT.load(client, name);

        InsertResp autoRes = client.insert(InsertReq.builder()
                .collectionName(name)
                .data(Arrays.asList(omittedKeyRow("auto1"), omittedKeyRow("auto2")))
                .build());
        assertEquals(Arrays.<Object>asList("1", "2"), autoRes.getPrimaryKeys());

        InsertResp expRes = client.insert(InsertReq.builder()
                .collectionName(name)
                .data(Arrays.asList(
                        varcharRow("custom-a", "exp1"),
                        varcharRow("custom-a", "exp2"),
                        varcharRow("1", "dup-auto")))
                .build());
        assertEquals(Arrays.<Object>asList("custom-a", "custom-a", "1"), expRes.getPrimaryKeys());

        OpenGaussMilvusException mixed = assertThrows(OpenGaussMilvusException.class, () -> client.insert(
                InsertReq.builder().collectionName(name)
                        .data(Arrays.asList(varcharRow("mixed-1", "m1"), omittedKeyRow("m2"))).build()));
        assertEquals(ErrorCode.INVALID_PARAMS, mixed.getErrorCode());

        verifyVarCharAutoIdLongBulkAndUpsert(client, name, copyStages);
        String physical = InsertIT.physical(name);
        client.dropCollection(DropCollectionReq.builder().collectionName(name).build());
        assertFalse(sequenceExists(observer, physical + "_auto"));
    }

    private static void verifyVarCharAutoIdLongBulkAndUpsert(
            OpenGaussMilvusClient client, String name, AtomicInteger copyStages) {
        int bulkCount = 520;
        List<JsonObject> bulkAutoRows = omittedKeyBatch(bulkCount, "bulk-");
        copyStages.set(0);
        InsertResp bulkAuto = client.insert(InsertReq.builder().collectionName(name).data(bulkAutoRows).build());
        assertEquals(1, copyStages.get());
        assertEquals("3", bulkAuto.getPrimaryKeys().get(0));
        assertEquals("522", bulkAuto.getPrimaryKeys().get(bulkCount - 1));

        List<JsonObject> bulkExpRows = new ArrayList<>(bulkCount);
        List<Object> bulkExpExpected = new ArrayList<>(bulkCount);
        for (int index = 0; index < bulkCount; index++) {
            String key = String.format("exp-bin-%04d", index);
            bulkExpRows.add(varcharRow(key, "exp-" + index));
            bulkExpExpected.add(key);
        }
        InsertResp bulkExp = client.insert(InsertReq.builder().collectionName(name).data(bulkExpRows).build());
        assertEquals(2, copyStages.get());
        assertEquals(bulkExpExpected, bulkExp.getPrimaryKeys());

        UpsertResp fullUpsert = client.upsert(UpsertReq.builder()
                .collectionName(name)
                .data(Collections.singletonList(varcharRow("2", "upserted")))
                .build());
        String newKey = asString(fullUpsert.getPrimaryKeys().get(0));
        assertEquals("523", newKey);
        assertTrue(client.get(GetReq.builder().collectionName(name)
                .ids(Collections.<Object>singletonList("2")).build()).getQueryResults().isEmpty());

        JsonObject patch = new JsonObject();
        patch.addProperty("custom_key", newKey);
        patch.addProperty("title", "partial-updated");
        UpsertResp partialUpsert = client.upsert(UpsertReq.builder()
                .collectionName(name).partialUpdate(true).data(Collections.singletonList(patch)).build());
        assertEquals(Collections.<Object>singletonList(newKey), partialUpsert.getPrimaryKeys());
        assertEquals("partial-updated", client.get(GetReq.builder().collectionName(name)
                .ids(Collections.<Object>singletonList(newKey))
                .outputFields(Collections.singletonList("title")).build())
                .getQueryResults().get(0).getEntity().get("title"));
    }

    private static void verifyVarCharAutoIdShortBase36(OpenGaussMilvusClient client, AtomicInteger copyStages) {
        String name = "pr2_varchar_auto_short2";
        CreateCollectionReq req = SchemaTest.request(name, DataType.VarChar, true);
        req.getCollectionSchema().getField("custom_key").setMaxLength(2);
        client.createCollection(req);
        QueryIT.load(client, name);

        copyStages.set(0);
        InsertResp res = client.insert(InsertReq.builder()
                .collectionName(name).data(omittedKeyBatch(520, "s2-")).build());
        assertEquals(1, copyStages.get());
        assertEquals("0", res.getPrimaryKeys().get(0));
        assertEquals("z", res.getPrimaryKeys().get(35));
        assertEquals("10", res.getPrimaryKeys().get(36));
        Set<String> seen = new HashSet<>();
        for (Object key : res.getPrimaryKeys()) {
            String text = asString(key);
            assertTrue("Invalid base36 key: " + text, text.matches("[0-9a-z]{1,2}"));
            assertTrue("Duplicate key: " + text, seen.add(text));
        }
        UpsertResp upserted = client.upsert(UpsertReq.builder()
                .collectionName(name)
                .data(Collections.singletonList(varcharRow("0", "replaced")))
                .build());
        String replacedKey = asString(upserted.getPrimaryKeys().get(0));
        assertNotEquals("0", replacedKey);
        assertTrue(replacedKey.matches("[0-9a-z]{1,2}"));
        assertFalse(seen.contains(replacedKey));
    }

    private static void verifyVarCharAutoIdOverflow(OpenGaussMilvusClient client) {
        String name = "pr2_varchar_auto_short1";
        CreateCollectionReq req = SchemaTest.request(name, DataType.VarChar, true);
        req.getCollectionSchema().getField("custom_key").setMaxLength(1);
        client.createCollection(req);
        InsertResp filled = client.insert(InsertReq.builder()
                .collectionName(name).data(omittedKeyBatch(36, "k")).build());
        assertEquals(36, filled.getInsertCnt());
        assertEquals("0", filled.getPrimaryKeys().get(0));
        assertEquals("z", filled.getPrimaryKeys().get(35));

        OpenGaussMilvusException overflow = assertThrows(OpenGaussMilvusException.class, () -> client.insert(
                InsertReq.builder().collectionName(name)
                        .data(Collections.singletonList(omittedKeyRow("overflow"))).build()));
        assertEquals(ErrorCode.INVALID_PARAMS, overflow.getErrorCode());
        assertEquals(36L, client.getCollectionStats(GetCollectionStatsReq.builder()
                .collectionName(name).build()).getNumOfEntities().longValue());

        InsertResp explicitAfterExhaust = client.insert(InsertReq.builder()
                .collectionName(name)
                .data(Collections.singletonList(varcharRow("Z", "explicit")))
                .build());
        assertEquals(Collections.<Object>singletonList("Z"), explicitAfterExhaust.getPrimaryKeys());
    }

    @Test
    public void unloadAgnosticConditionalDeleteAndMissingPartition() {
        String name = "pr2_unload_delete";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            client.createPartition(CreatePartitionReq.builder()
                    .collectionName(name).partitionName("p1").build());
            client.insert(InsertReq.builder().collectionName(name)
                    .data(Arrays.asList(InsertIT.row(1L, "drop_me"), InsertIT.row(2L, "keep_me"))).build());
            client.insert(InsertReq.builder().collectionName(name).partitionName("p1")
                    .data(Arrays.asList(InsertIT.row(3L, "drop_p1"), InsertIT.row(4L, "keep_p1"))).build());

            DeleteResp deletedAll = client.delete(DeleteReq.builder()
                    .collectionName(name).filter("title == \"drop_me\"").build());
            assertEquals(1L, deletedAll.getDeleteCnt());
            DeleteResp deletedP1 = client.delete(DeleteReq.builder()
                    .collectionName(name).partitionName("p1").filter("title == \"drop_p1\"").build());
            assertEquals(1L, deletedP1.getDeleteCnt());

            assertMissingPartitionRejected(client, DeleteReq.builder().collectionName(name)
                    .partitionName("no_such_partition").filter("title == \"keep_me\"").build());
            assertMissingPartitionRejected(client, DeleteReq.builder().collectionName(name)
                    .partitionName("no_such_partition").ids(Collections.<Object>singletonList(2L)).build());

            QueryIT.load(client, name);
            client.releaseCollection(ReleaseCollectionReq.builder().collectionName(name).build());
            DeleteResp deletedAfterRelease = client.delete(DeleteReq.builder()
                    .collectionName(name).filter("title == \"keep_p1\"").build());
            assertEquals(1L, deletedAfterRelease.getDeleteCnt());

            client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
            QueryResp remaining = client.query(QueryReq.builder()
                    .collectionName(name).filter("custom_key > 0").limit(10).build());
            assertEquals(1, remaining.getQueryResults().size());
            assertEquals(2L, asLong(remaining.getQueryResults().get(0).getEntity().get("custom_key")));
        }
    }

    private static void assertMissingPartitionRejected(OpenGaussMilvusClient client, DeleteReq req) {
        OpenGaussMilvusException error = assertThrows(
                OpenGaussMilvusException.class, () -> client.delete(req));
        assertEquals(ErrorCode.INVALID_PARAMS, error.getErrorCode());
        assertTrue(error.getMessage().toLowerCase(Locale.ROOT).contains("partition not found"));
    }

    @Test
    public void unicodeFieldNamesEndToEndAndLegacyReadability() throws Exception {
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            verifyUnicodeCollectionEndToEnd(client);
            verifyLegacyFieldReadability(client, observer, sql);
        }
    }

    private static void verifyUnicodeCollectionEndToEnd(OpenGaussMilvusClient client) {
        String name = "pr2_unicode_fields";
        CreateCollectionReq.CollectionSchema schema =
                CreateCollectionReq.CollectionSchema.builder().enableDynamicField(false).build();
        schema.addField(AddFieldReq.builder()
                .fieldName("\u7f16\u53f7").dataType(DataType.Int64).isPrimaryKey(true).build());
        schema.addField(AddFieldReq.builder()
                .fieldName("\u6807\u9898_1").dataType(DataType.VarChar).maxLength(32).build());
        schema.addField(AddFieldReq.builder()
                .fieldName("\u03b1\u03b2\u03b3_2").dataType(DataType.Int64).build());
        schema.addField(AddFieldReq.builder()
                .fieldName("\u5411\u91cf_1").dataType(DataType.FloatVector).dimension(2).build());
        client.createCollection(CreateCollectionReq.builder()
                .collectionName(name).collectionSchema(schema).build());
        client.createIndex(CreateIndexReq.builder().collectionName(name)
                .indexParams(Collections.singletonList(IndexParam.builder()
                        .fieldName("\u5411\u91cf_1")
                        .indexType(IndexParam.IndexType.FLAT)
                        .metricType(IndexParam.MetricType.L2).build()))
                .build());
        client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());

        client.insert(InsertReq.builder().collectionName(name).data(Arrays.asList(
                unicodeRow(1L, "\u6d4b\u8bd5", 20L, "[1,0]"),
                unicodeRow(2L, "\u5176\u4ed6", 5L, "[0,1]"))).build());

        QueryResp filtered = client.query(QueryReq.builder()
                .collectionName(name)
                .filter("\u6807\u9898_1 == \"\u6d4b\u8bd5\" and \u03b1\u03b2\u03b3_2 > 10")
                .outputFields(Arrays.asList("\u7f16\u53f7", "\u6807\u9898_1", "\u03b1\u03b2\u03b3_2"))
                .limit(10).build());
        assertEquals(1, filtered.getQueryResults().size());
        assertEquals(1L, asLong(filtered.getQueryResults().get(0).getEntity().get("\u7f16\u53f7")));

        SearchResp searched = client.search(SearchReq.builder()
                .collectionName(name).annsField("\u5411\u91cf_1")
                .data(Collections.singletonList(new FloatVec(Arrays.asList(1F, 0F))))
                .filter("\u6807\u9898_1 == \"\u6d4b\u8bd5\"")
                .topK(2).outputFields(Collections.singletonList("\u6807\u9898_1")).build());
        assertEquals(1, searched.getSearchResults().get(0).size());
        assertEquals(1L, asLong(searched.getSearchResults().get(0).get(0).getId()));

        verifyUnicodeFieldMaintenance(client, name);
    }

    private static void verifyUnicodeFieldMaintenance(OpenGaussMilvusClient client, String name) {
        client.addCollectionField(AddCollectionFieldReq.builder()
                .collectionName(name).fieldName("\u5907\u6ce8_3")
                .dataType(DataType.VarChar).maxLength(32).isNullable(true).build());
        client.alterCollectionField(AlterCollectionFieldReq.builder()
                .collectionName(name).fieldName("\u6807\u9898_1").property("max_length", "64").build());
        client.dropCollectionField(DropCollectionFieldReq.builder()
                .collectionName(name).fieldName("\u5907\u6ce8_3").build());

        for (String bad : Arrays.asList("_foo", "AND", "Exists", "none", "a\u0000b", "\u5b57\u6bb5\uff01")) {
            assertThrows(OpenGaussMilvusException.class, () -> client.addCollectionField(
                    AddCollectionFieldReq.builder()
                            .collectionName(name).fieldName(bad)
                            .dataType(DataType.Int64).isNullable(true).build()));
        }
    }

    private static void verifyLegacyFieldReadability(
            OpenGaussMilvusClient client, Connection observer, Statement sql) throws Exception {
        String legacyName = "pr2_legacy_fields";
        CollectionDefinition legacyDef = createLegacyCollection(observer, sql, legacyName);
        assertEquals(legacyName, legacyDef.getName());
        assertTrue(client.describeCollection(DescribeCollectionReq.builder()
                .collectionName(legacyName).build()).getFieldNames().contains("_legacy"));
        client.createIndex(CreateIndexReq.builder().collectionName(legacyName)
                .indexParams(Collections.singletonList(IndexParam.builder()
                        .fieldName("vec").indexType(IndexParam.IndexType.FLAT)
                        .metricType(IndexParam.MetricType.L2).build()))
                .build());
        client.loadCollection(LoadCollectionReq.builder().collectionName(legacyName).build());

        JsonObject row = new JsonObject();
        row.addProperty("id", 7L);
        row.addProperty("_legacy", "old_ok");
        row.addProperty("exists", 42L);
        row.add("vec", JsonParser.parseString("[1,2]"));
        client.insert(InsertReq.builder().collectionName(legacyName)
                .data(Collections.singletonList(row)).build());
        QueryResp queried = client.query(QueryReq.builder()
                .collectionName(legacyName).filter("_legacy == \"old_ok\"")
                .outputFields(Arrays.asList("id", "_legacy", "exists")).limit(10).build());
        assertEquals(1, queried.getQueryResults().size());
        assertEquals(42L, asLong(queried.getQueryResults().get(0).getEntity().get("exists")));
        client.alterCollectionField(AlterCollectionFieldReq.builder()
                .collectionName(legacyName).fieldName("_legacy").property("max_length", "32").build());
        client.dropCollectionField(DropCollectionFieldReq.builder()
                .collectionName(legacyName).fieldName("exists").build());
    }

    private static CollectionDefinition createLegacyCollection(
            Connection observer, Statement sql, String legacyName) throws Exception {
        io.milvus.grpc.CollectionSchema legacyProto = io.milvus.grpc.CollectionSchema.newBuilder()
                .setName(legacyName)
                .addFields(io.milvus.grpc.FieldSchema.newBuilder()
                        .setName("id").setFieldID(100).setIsPrimaryKey(true)
                        .setDataType(io.milvus.grpc.DataType.Int64))
                .addFields(io.milvus.grpc.FieldSchema.newBuilder()
                        .setName("_legacy").setFieldID(101).setNullable(true)
                        .setDataType(io.milvus.grpc.DataType.VarChar)
                        .addTypeParams(io.milvus.grpc.KeyValuePair.newBuilder()
                                .setKey("max_length").setValue("16")))
                .addFields(io.milvus.grpc.FieldSchema.newBuilder()
                        .setName("exists").setFieldID(102).setNullable(true)
                        .setDataType(io.milvus.grpc.DataType.Int64))
                .addFields(io.milvus.grpc.FieldSchema.newBuilder()
                        .setName("vec").setFieldID(103)
                        .setDataType(io.milvus.grpc.DataType.FloatVector)
                        .addTypeParams(io.milvus.grpc.KeyValuePair.newBuilder()
                                .setKey("dim").setValue("2")))
                .build();
        CollectionDefinition legacyDef = CollectionDefinition.fromJson(
                CatalogDefinitionCodecTest.envelope(legacyProto, true)).withPartitions(true);
        String table = "_og_data_" + UUID.randomUUID().toString().replace("-", "");
        sql.execute("CREATE TABLE \"" + table
                + "\" (\"_og_row_id\" BIGSERIAL PRIMARY KEY, \"f100\" BIGINT NOT NULL,"
                + " \"f101\" TEXT, \"f102\" BIGINT, \"f103\" pg_catalog.vector(2) NOT NULL,"
                + " \"_og_deleted\" BOOLEAN NOT NULL DEFAULT FALSE,"
                + " \"_og_dynamic\" JSONB NOT NULL DEFAULT '{}'::jsonb,"
                + " \"_og_partition\" TEXT NOT NULL DEFAULT '_default')");
        sql.execute("COMMENT ON TABLE " + table + " IS 'og_milvus:v1:collection:" + table.substring(9) + "'");
        try (PreparedStatement insertCatalog = observer.prepareStatement(
                "INSERT INTO _og_milvus_collections (name, definition, loaded, indexes,physical_name)"
                        + " VALUES (?, ?, true, '{}',?)")) {
            insertCatalog.setString(1, legacyName);
            insertCatalog.setString(2, legacyDef.toJson());
            insertCatalog.setString(3, table);
            insertCatalog.executeUpdate();
        }
        return legacyDef;
    }

    @Test
    public void structuredSanitizedDiagnosticsAgainstRealDatabase() throws Exception {
        verifyAuthFailureDiagnostic();
        verifyConnectionRefusedDiagnostic();
        verifyLockCancelDisconnectAndRedaction();
    }

    private static void verifyAuthFailureDiagnostic() {
        String bogusSecret = UUID.randomUUID().toString();
        JdbcConnectionConfig badAuth = JdbcConnectionConfig.builder()
                .url(IntegrationSupport.jdbcUrl())
                .user(IntegrationSupport.jdbcUser())
                .password(bogusSecret.toCharArray())
                .connectTimeoutSeconds(5)
                .build();
        OpenGaussMilvusException authErr = assertThrows(
                OpenGaussMilvusException.class, () -> TestConnections.client(badAuth));
        assertEquals(OpenGaussMilvusException.STAGE_CONNECT, authErr.getStage());
        assertTrue("Expected 28* SQLSTATE, got " + authErr.getSqlState(),
                authErr.getSqlState() != null && authErr.getSqlState().startsWith("28"));
        assertFalse(authErr.isConnectionLost());
        assertFalse(authErr.isTimedOut());
        assertFalse(authErr.isRetryable());
        assertTrue(authErr.getDiagnostic().contains("authentication failed"));
        assertFalse(authErr.getMessage().contains(bogusSecret));
        assertFalse(authErr.getDiagnostic().contains(bogusSecret));
        assertFalse(authErr.getDiagnostic().contains(IntegrationSupport.jdbcUser()));
    }

    private static void verifyConnectionRefusedDiagnostic() throws Exception {
        int closedPort;
        try (ServerSocket socket = new ServerSocket(0)) {
            closedPort = socket.getLocalPort();
        }
        String bogusSecret = UUID.randomUUID().toString();
        JdbcConnectionConfig refusedConfig = JdbcConnectionConfig.builder()
                .url("jdbc:opengauss://127.0.0.1:" + closedPort + "/postgres")
                .user("refused_user")
                .password(bogusSecret.toCharArray())
                .connectTimeoutSeconds(3)
                .build();
        OpenGaussMilvusException refusedErr = assertThrows(
                OpenGaussMilvusException.class, () -> TestConnections.client(refusedConfig));
        assertEquals(OpenGaussMilvusException.STAGE_CONNECT, refusedErr.getStage());
        assertFalse(refusedErr.isConnectionLost());
        assertFalse(refusedErr.isTimedOut());
        assertFalse(refusedErr.isRetryable());
        assertTrue("Unexpected diagnostic: " + refusedErr.getDiagnostic(),
                refusedErr.getDiagnostic().contains("connection refused"));
        assertFalse(refusedErr.getDiagnostic().contains(Integer.toString(closedPort)));
        assertFalse(refusedErr.getDiagnostic().contains(bogusSecret));
    }

    private static void verifyLockCancelDisconnectAndRedaction() throws Exception {
        String name = "pr2_diag_cancel_lock";
        SearchSqlTrace trace = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(trace);
                Connection blocker = IntegrationSupport.observer();
                Connection contender = IntegrationSupport.observer();
                Connection killer = IntegrationSupport.observer()) {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            QueryIT.load(client, name);
            String table = InsertIT.physical(name);

            verifyLockUnavailable55P03(blocker, contender, table);
            verifyQueryCancel57014(client, trace, blocker, killer, name);
            verifyRowValueRedactedOnConstraintViolation(client, killer, name, table);
        }
    }

    private static void verifyLockUnavailable55P03(
            Connection blocker, Connection contender, String table) throws Exception {
        blocker.setAutoCommit(false);
        contender.setAutoCommit(false);
        try (Statement lockStmt = blocker.createStatement();
                Statement nowaitStmt = contender.createStatement()) {
            lockStmt.execute("LOCK TABLE \"" + table + "\" IN ACCESS EXCLUSIVE MODE");
            SQLException rawLockErr = assertThrows(
                    SQLException.class,
                    () -> nowaitStmt.execute("LOCK TABLE \"" + table + "\" IN ACCESS SHARE MODE NOWAIT"));
            OpenGaussMilvusException lockErr = JdbcDiagnostics.failure(
                    "JDBC transaction did not complete reliably",
                    rawLockErr,
                    "rolled_back",
                    OpenGaussMilvusException.STAGE_EXECUTE);
            assertEquals(OpenGaussMilvusException.STAGE_EXECUTE, lockErr.getStage());
            assertEquals("55P03", lockErr.getSqlState());
            assertFalse(lockErr.isConnectionLost());
            assertFalse(lockErr.isRetryable());
            assertTrue(lockErr.getDiagnostic().contains("lock unavailable"));
            assertFalse(lockErr.getDiagnostic().contains(table));
        } finally {
            contender.rollback();
            blocker.rollback();
        }
    }

    private static void verifyQueryCancel57014(
            OpenGaussMilvusClient client,
            SearchSqlTrace trace,
            Connection blocker,
            Connection killer,
            String name) throws Exception {
        String table = InsertIT.physical(name);
        Connection latest = trace.latestConnection();
        long backendPid = IntegrationSupport.backendPid(latest);
        latest.commit();

        CountDownLatch enteredWait = new CountDownLatch(1);
        trace.beforePrepare((conn, sqlText) -> {
            if (sqlText.contains("\"" + table + "\"")) {
                enteredWait.countDown();
            }
        });
        blocker.setAutoCommit(false);
        ExecutorService pool = TestConnections.singleWorker();
        try (Statement lockStmt = blocker.createStatement()) {
            lockStmt.execute("LOCK TABLE \"" + table + "\" IN ACCESS EXCLUSIVE MODE");
            Future<OpenGaussMilvusException> canceled = pool.submit(() -> assertThrows(
                    OpenGaussMilvusException.class,
                    () -> client.query(QueryReq.builder().collectionName(name)
                            .filter("custom_key > 0").limit(1).build())));
            assertTrue(enteredWait.await(5, TimeUnit.SECONDS));
            Thread.sleep(200L);
            try (PreparedStatement cancelStmt = killer.prepareStatement("SELECT pg_cancel_backend(?)")) {
                cancelStmt.setLong(1, backendPid);
                cancelStmt.execute();
            }
            OpenGaussMilvusException cancelErr = canceled.get(10, TimeUnit.SECONDS);
            assertEquals(OpenGaussMilvusException.STAGE_EXECUTE, cancelErr.getStage());
            assertEquals("57014", cancelErr.getSqlState());
            assertFalse(cancelErr.isTimedOut());
            assertFalse(cancelErr.isConnectionLost());
            assertFalse(cancelErr.isRetryable());
            assertTrue(cancelErr.getDiagnostic().contains("query canceled"));
        } finally {
            blocker.rollback();
            pool.shutdownNow();
        }
    }

    private static void verifyRowValueRedactedOnConstraintViolation(
            OpenGaussMilvusClient client, Connection observer, String name, String table) throws Exception {
        String secretRow = "pii-row-secret-42";
        try (Statement stmt = observer.createStatement()) {
            stmt.execute("ALTER TABLE \"" + table
                    + "\" ADD CONSTRAINT pr2_no_secret CHECK (f102 <> '" + secretRow + "')");
        }
        try {
            OpenGaussMilvusException err = assertThrows(OpenGaussMilvusException.class, () -> client.insert(
                    InsertReq.builder().collectionName(name)
                            .data(Collections.singletonList(InsertIT.row(99L, secretRow))).build()));
            assertEquals("23514", err.getSqlState());
            assertFalse(err.getMessage().contains(secretRow));
            assertFalse(err.getDiagnostic().contains(secretRow));
        } finally {
            try (Statement stmt = observer.createStatement()) {
                stmt.execute("ALTER TABLE \"" + table + "\" DROP CONSTRAINT IF EXISTS pr2_no_secret");
            }
        }
    }

    private static JsonObject omittedKeyRow(String title) {
        JsonObject row = InsertIT.row(0L, title);
        row.remove("custom_key");
        return row;
    }

    private static List<JsonObject> omittedKeyBatch(int count, String prefix) {
        List<JsonObject> rows = new ArrayList<>(count);
        for (int index = 0; index < count; index++) {
            rows.add(omittedKeyRow(prefix + index));
        }
        return rows;
    }

    private static JsonObject varcharRow(String key, String title) {
        JsonObject row = InsertIT.row(0L, title);
        row.addProperty("custom_key", key);
        return row;
    }

    private static JsonObject unicodeRow(long id, String title, long metric, String vectorJson) {
        JsonObject row = new JsonObject();
        row.addProperty("\u7f16\u53f7", id);
        row.addProperty("\u6807\u9898_1", title);
        row.addProperty("\u03b1\u03b2\u03b3_2", metric);
        row.add("\u5411\u91cf_1", JsonParser.parseString(vectorJson));
        return row;
    }

    private static long asLong(Object value) {
        assertTrue("Expected numeric value", value instanceof Number);
        return ((Number) value).longValue();
    }

    private static String asString(Object value) {
        assertTrue("Expected String value", value instanceof String);
        return (String) value;
    }

    private static boolean sequenceExists(Connection observer, String sequenceName) throws Exception {
        try (PreparedStatement stmt = observer.prepareStatement(
                "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_class c"
                        + " JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace"
                        + " WHERE n.nspname=? AND c.relname=? AND c.relkind='S')")) {
            stmt.setString(1, IntegrationSupport.schemaName());
            stmt.setString(2, sequenceName);
            try (ResultSet rows = stmt.executeQuery()) {
                rows.next();
                return rows.getBoolean(1);
            }
        }
    }
}
