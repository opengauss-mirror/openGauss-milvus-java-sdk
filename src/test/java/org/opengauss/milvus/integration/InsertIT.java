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
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.UpsertReq;
import io.milvus.v2.service.vector.response.InsertResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.WriteOptions;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Real openGauss batch writes, generated keys and rollback.
 *
 * @since 0.1.0
 */
public class InsertIT {
    @Test
    public void emptyStringsAndEmptyDefaultsSurviveEveryConnectionKind() throws Exception {
        try (OpenGaussMilvusClient url = IntegrationSupport.client();
                OpenGaussMilvusClient dataSource = IntegrationSupport.client("empty_strings")) {
            int route = 0;
            for (OpenGaussMilvusClient client : Arrays.asList(url, dataSource)) {
                String name = "empty_defaults_" + route++;
                CreateCollectionReq schema = SchemaTest.request(name, DataType.Int64, false);
                schema.getCollectionSchema().addField(AddFieldReq.builder().fieldName("text")
                        .dataType(DataType.VarChar).maxLength(32).build());
                schema.getCollectionSchema().addField(AddFieldReq.builder().fieldName("empty")
                        .dataType(DataType.VarChar).maxLength(32).defaultValue("").build());
                client.createCollection(schema);
                java.util.List<JsonObject> values = new java.util.ArrayList<>();
                for (int key = 1; key <= 2; key++) {
                    JsonObject row = new JsonObject();
                    row.addProperty("custom_key", key);
                    row.addProperty("title", "");
                    row.addProperty("text", "");
                    row.add("embedding", JsonParser.parseString("[0,0]"));
                    if (key == 1) {
                        row.addProperty("empty", "");
                    }
                    values.add(row);
                }
                client.insert(InsertReq.builder().collectionName(name).data(values).build());
                client.createIndex(io.milvus.v2.service.index.request.CreateIndexReq.builder()
                        .collectionName(name).indexParams(Collections.singletonList(
                                io.milvus.v2.common.IndexParam.builder().fieldName("embedding")
                                        .indexType(io.milvus.v2.common.IndexParam.IndexType.FLAT)
                                        .metricType(io.milvus.v2.common.IndexParam.MetricType.L2)
                                        .build())).build());
                client.loadCollection(io.milvus.v2.service.collection.request.LoadCollectionReq.builder()
                        .collectionName(name).build());
                verifyEmptyDefaults(client, name);
            }
        }
    }

    private static void verifyEmptyDefaults(OpenGaussMilvusClient client, String name) throws Exception {
        java.util.List<String> fields = Arrays.asList("text", "empty");
        io.milvus.v2.service.vector.response.GetResp got = client.get(
                GetReq.builder().collectionName(name).ids(Arrays.asList(1L, 2L))
                        .outputFields(fields).build());
        assertEquals(2, got.getQueryResults().size());
        for (io.milvus.v2.service.vector.response.QueryResp.QueryResult result : got.getQueryResults()) {
            assertEquals("", result.getEntity().get("text"));
            assertEquals("", result.getEntity().get("empty"));
        }
        io.milvus.v2.service.vector.response.QueryResp query = client.query(
                io.milvus.v2.service.vector.request.QueryReq.builder().collectionName(name)
                        .filter("custom_key > 0").limit(2).outputFields(fields).build());
        assertEquals(2, query.getQueryResults().size());
        for (io.milvus.v2.service.vector.response.QueryResp.QueryResult result : query.getQueryResults()) {
            assertEquals("", result.getEntity().get("text"));
            assertEquals("", result.getEntity().get("empty"));
        }
        try (org.opengauss.milvus.iterator.OpenGaussQueryIterator iterator = client.queryIterator(
                io.milvus.v2.service.vector.request.QueryIteratorReq.builder()
                        .collectionName(name).limit(-1).batchSize(1).outputFields(fields).build())) {
            int count = 0;
            while (true) {
                java.util.List<io.milvus.response.QueryResultsWrapper.RowRecord> page = iterator.next();
                if (page.isEmpty()) {
                    break;
                }
                for (io.milvus.response.QueryResultsWrapper.RowRecord row : page) {
                    assertEquals("", row.get("text"));
                    assertEquals("", row.get("empty"));
                    count++;
                }
            }
            assertEquals(2, count);
        }
    }

    @Test
    public void nullableEmptyVarcharAndDefaultAgreeAcrossInsertRoutes()
            throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        AtomicInteger stages = countCopyStages(source);
        try (OpenGaussMilvusClient auto = TestConnections.client(source, 30, copyOptions("auto"));
                OpenGaussMilvusClient off = TestConnections.client(source, 30, copyOptions("off"));
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            String autoName = "copy_empty_nullable_auto";
            String offName = "copy_empty_nullable_off";
            for (String name : Arrays.asList(autoName, offName)) {
                CreateCollectionReq schema = SchemaTest.request(name, DataType.Int64, false);
                CreateCollectionReq.FieldSchema title = schema.getCollectionSchema().getField("title");
                title.setIsNullable(true);
                title.setDefaultValue("");
                auto.createCollection(schema);
            }
            JsonObject omitted = row(2, "omit this");
            omitted.remove("title");
            List<JsonObject> data = Arrays.asList(row(1, ""), omitted, row(3, "retained"));
            assertEquals(Arrays.asList(1L, 2L, 3L), off.insert(
                    InsertReq.builder().collectionName(offName).data(data).build()).getPrimaryKeys());
            assertEquals(Arrays.asList(1L, 2L, 3L), auto.insert(
                    InsertReq.builder().collectionName(autoName).data(data).build()).getPrimaryKeys());
            List<String> expected = Arrays.asList("", "", "retained");
            assertEquals(expected, storedTitles(sql, offName));
            assertEquals(expected, storedTitles(sql, autoName));
            assertEquals(1, stages.get());
        }
    }

    @Test
    public void nonNullableJsonNullRejectsBothRoutesWithoutChangingCommittedRows()
            throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        AtomicInteger stages = countCopyStages(source);
        try (Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement();
                OpenGaussMilvusClient auto = TestConnections.client(source, 30, copyOptions("auto"));
                OpenGaussMilvusClient off = TestConnections.client(source, 30, copyOptions("off"))) {
            String name = "copy_json_null_not_null";
            auto.createCollection(SchemaTest.request(name, DataType.VarChar, false));
            auto.insert(InsertReq.builder().collectionName(name)
                    .data(Collections.singletonList(varcharKey("first", "original"))).build());
            JsonObject nullKey = varcharKey("unused", "new");
            nullKey.add("custom_key", com.google.gson.JsonNull.INSTANCE);
            JsonObject nullTitle = varcharKey("second", "unused");
            nullTitle.add("title", com.google.gson.JsonNull.INSTANCE);
            for (JsonObject invalid : Arrays.asList(nullKey, nullTitle)) {
                UpsertReq request = UpsertReq.builder().collectionName(name)
                        .data(Arrays.asList(varcharKey("first", "must roll back"), invalid)).build();
                for (OpenGaussMilvusClient client : Arrays.asList(off, auto)) {
                    assertThrows(OpenGaussMilvusException.class, () -> client.upsert(request));
                    assertEquals(Collections.singletonList("original"), storedTitles(sql, name));
                    try (ResultSet rows = sql.executeQuery("SELECT \"__deleted\" FROM \"" + physical(name) + "\"")) {
                        assertTrue(rows.next());
                        assertFalse(rows.getBoolean(1));
                        assertFalse(rows.next());
                    }
                }
            }
            assertEquals(0, stages.get());
        }
    }

    private static WriteOptions copyOptions(String mode) {
        return new WriteOptions(mode, 2, 4096, 262144, 100);
    }

    private static AtomicInteger countCopyStages(SearchSqlTrace source) {
        return IntegrationSupport.countCopyStages(source);
    }

    private static List<String> storedTitles(Statement sql, String name) throws Exception {
        List<String> titles = new ArrayList<>();
        try (ResultSet rows = sql.executeQuery("SELECT f102 FROM \"" + physical(name)
                + "\" ORDER BY \"__row_id\"")) {
            while (rows.next()) {
                titles.add(rows.getString(1));
            }
        }
        return titles;
    }

    private static JsonObject varcharKey(String key, String title) {
        JsonObject entity = row(1, title);
        entity.addProperty("custom_key", key);
        return entity;
    }

    @Test
    public void binaryThresholdSelectsExactlyOneTransportPerWholeBatch() throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        AtomicInteger transfers = IntegrationSupport.countCopyStages(source);
        try (OpenGaussMilvusClient client = TestConnections.client(source);
                OpenGaussMilvusClient text = TestConnections.client(source, 30,
                        new org.opengauss.milvus.WriteOptions("off", 512, 4096, 262144, 100));
                OpenGaussMilvusClient limited = TestConnections.client(source, 30,
                        new org.opengauss.milvus.WriteOptions("auto", 2, 32, 32, 100))) {
            String name = "copy_route_threshold";
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            String baseline = source.settingAfterCall("statement_timeout");
            for (int count : new int[] {511, 512, 513}) {
                writeKeys(client, name, count);
                assertEquals(Math.max(0, count - 511), transfers.get());
            }
            writeKeys(text, name, 512);
            writeKeys(limited, name, 2);
            assertEquals(2, transfers.get());
            assertEquals(baseline, source.settingAfterCall("statement_timeout"));
            try (Connection observer = IntegrationSupport.observer();
                    Statement query = observer.createStatement();
                    ResultSet rows = query.executeQuery("SELECT count(*) FROM pg_class"
                            + " WHERE relname LIKE '_og_mj_copy_%'")) {
                assertTrue(rows.next());
                assertEquals(0L, rows.getLong(1));
            }
        }
    }

    private static void writeKeys(OpenGaussMilvusClient client, String name, int count) {
        java.util.List<JsonObject> entities = new java.util.ArrayList<>();
        java.util.List<Object> ids = new java.util.ArrayList<>();
        for (long id = count; id > 0; id--) {
            entities.add(row(id, "threshold"));
            ids.add(id);
        }
        assertEquals(ids, client.insert(InsertReq.builder().collectionName(name).data(entities).build())
                .getPrimaryKeys());
    }

    @Test
    public void binaryTransferPreservesKeysFillfactorAndHasTextFallbacks() throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        AtomicInteger staged = IntegrationSupport.countCopyStages(source);
        String name = "binary_copy_rows";
        org.opengauss.milvus.WriteOptions options =
                new org.opengauss.milvus.WriteOptions("auto", 2, 32, 4096, 72);
        try (OpenGaussMilvusClient client = TestConnections.client(source, 30, options);
                java.sql.Connection observer = IntegrationSupport.observer();
                java.sql.Statement sql = observer.createStatement()) {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            try (java.sql.ResultSet result = sql.executeQuery(
                    "SELECT reloptions::text FROM pg_class WHERE oid='" + physical(name) + "'::regclass")) {
                org.junit.Assert.assertTrue(result.next());
                org.junit.Assert.assertTrue(result.getString(1).contains("fillfactor=72"));
            }
            assertEquals(Arrays.asList(7L, 3L), client.insert(InsertReq.builder().collectionName(name)
                    .data(Arrays.asList(row(7, "first"), row(3, "second"))).build()).getPrimaryKeys());
            assertEquals(1, staged.get());
            assertEquals(Collections.singletonList(4L), client.insert(InsertReq.builder().collectionName(name)
                    .data(Collections.singletonList(row(4, "below threshold"))).build()).getPrimaryKeys());
            assertEquals(1, staged.get());
            assertEquals(Arrays.asList(3L, 7L), client.upsert(
                    io.milvus.v2.service.vector.request.UpsertReq.builder().collectionName(name)
                            .data(Arrays.asList(row(3, "updated"), row(7, "updated"))).build()).getPrimaryKeys());
            assertEquals(2, staged.get());
            try (OpenGaussMilvusClient off = TestConnections.client(source, 30,
                    new org.opengauss.milvus.WriteOptions("off", 2, 32, 4096, 100))) {
                assertEquals(Arrays.asList(9L, 10L), off.insert(InsertReq.builder().collectionName(name)
                        .data(Arrays.asList(row(9, "text"), row(10, "text"))).build()).getPrimaryKeys());
                assertEquals(2, staged.get());
            }
            sql.execute("ALTER TABLE \"" + physical(name) + "\" ADD CONSTRAINT copy_fail CHECK(f100 <> 21)");
            OpenGaussMilvusException rolledBack = assertThrows(OpenGaussMilvusException.class,
                    () -> client.upsert(io.milvus.v2.service.vector.request.UpsertReq.builder().collectionName(name)
                            .data(Arrays.asList(row(3, "must survive"), row(21, "reject"))).build()));
            assertEquals("23514", rolledBack.getSqlState());
            assertEquals("rolled_back", rolledBack.getCommitOutcome());
            QueryIT.load(client, name);
            assertEquals("updated", client.get(io.milvus.v2.service.vector.request.GetReq.builder()
                    .collectionName(name).ids(Collections.singletonList(3L))
                    .outputFields(Collections.singletonList("title"))
                    .build()).getQueryResults().get(0).getEntity().get("title"));
        }
    }

    @Test
    public void dynamicFieldsRejectProvidedAutoIdKeys() throws Exception {
        String name = "dynamic_auto_guard";
        io.milvus.v2.service.collection.request.CreateCollectionReq request =
                SchemaTest.request(name, DataType.Int64, true);
        request.getCollectionSchema().setEnableDynamicField(true);
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            client.createCollection(request);
            JsonObject row = row(999L, "dynamic");
            row.addProperty("extra", 7);
            org.junit.Assert.assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            client.insert(
                                    InsertReq.builder()
                                            .collectionName(name)
                                            .data(Collections.singletonList(row))
                                            .build()));
            assertEquals(0L, count(name));
            row.remove("custom_key");
            String original = row.toString();
            InsertResp inserted =
                    client.insert(
                            InsertReq.builder()
                                    .collectionName(name)
                                    .data(Collections.singletonList(row))
                                    .build());
            assertTrue(inserted.getPrimaryKeys().get(0) instanceof Long);
            assertEquals(original, row.toString());
            assertEquals(1L, count(name));
        }
    }

    @Test
    public void officialScalarConversionsReachTheDatabase() throws Exception {
        String name = "coerced_rows";
        io.milvus.v2.service.collection.request.CreateCollectionReq request =
                SchemaTest.request(name, DataType.Int64, false);
        request.getCollectionSchema()
                .addField(
                        io.milvus.v2.service.collection.request.AddFieldReq.builder()
                                .fieldName("small")
                                .dataType(DataType.Int8)
                                .build());
        request.getCollectionSchema()
                .addField(
                        io.milvus.v2.service.collection.request.AddFieldReq.builder()
                                .fieldName("flag")
                                .dataType(DataType.Bool)
                                .build());
        JsonObject entity = row(0, "converted");
        entity.addProperty("custom_key", 3.9);
        entity.addProperty("small", -128);
        entity.addProperty("flag", "TRUE");
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            client.createCollection(request);
            assertEquals(
                    Collections.<Object>singletonList(3L),
                    client.insert(
                                    InsertReq.builder()
                                            .collectionName(name)
                                            .data(Collections.singletonList(entity))
                                            .build())
                            .getPrimaryKeys());
            try (Connection observer = IntegrationSupport.observer();
                    Statement statement = observer.createStatement();
                    ResultSet rows =
                            statement.executeQuery(
                                    "SELECT f103,f104 FROM \"" + physical(name) + "\"")) {
                rows.next();
                assertEquals(-128, rows.getInt(1));
                assertTrue(rows.getBoolean(2));
            }
        }
    }

    @Test
    public void integerOverflowRejectsTheWholeWriteBeforeAnyRowIsStored() throws Exception {
        String name = "integer_range";
        CreateCollectionReq request = SchemaTest.request(name, DataType.Int64, false);
        request.getCollectionSchema()
                .addField(AddFieldReq.builder().fieldName("small").dataType(DataType.Int8).build());
        request.getCollectionSchema().addField(AddFieldReq.builder().fieldName("numbers")
                .dataType(DataType.Array).elementType(DataType.Int8).maxCapacity(2).build());
        JsonObject stored = row(1, "original");
        stored.addProperty("small", -128);
        stored.add("numbers", JsonParser.parseString("[-128,127]"));
        JsonObject validFirst = stored.deepCopy();
        validFirst.addProperty("title", "must not replace original");
        JsonObject invalidScalar = row(12, "invalid scalar");
        invalidScalar.addProperty("small", 128);
        invalidScalar.add("numbers", JsonParser.parseString("[127]"));
        JsonObject invalidArray = invalidScalar.deepCopy();
        invalidArray.addProperty("small", 127);
        invalidArray.add("numbers", JsonParser.parseString("[127,-129]"));
        try (OpenGaussMilvusClient writer = IntegrationSupport.client();
                OpenGaussMilvusClient reader = IntegrationSupport.client()) {
            writer.createCollection(request);
            writer.insert(InsertReq.builder().collectionName(name)
                    .data(Collections.singletonList(stored)).build());
            for (JsonObject invalid : Arrays.asList(invalidScalar, invalidArray)) {
                List<JsonObject> batch = Arrays.asList(validFirst, invalid);
                assertEquals("not_started", assertThrows(OpenGaussMilvusException.class,
                        () -> writer.insert(InsertReq.builder().collectionName(name).data(batch).build()))
                        .getCommitOutcome());
                assertEquals("not_started", assertThrows(OpenGaussMilvusException.class,
                        () -> writer.upsert(UpsertReq.builder().collectionName(name).data(batch).build()))
                        .getCommitOutcome());
                assertEquals(1, count(name));
            }
            QueryIT.load(reader, name);
            java.util.List<io.milvus.v2.service.vector.response.QueryResp.QueryResult> results =
                    reader.get(GetReq.builder().collectionName(name)
                            .ids(Arrays.asList(1L, 12L)).outputFields(Arrays.asList("title", "small", "numbers"))
                            .build()).getQueryResults();
            assertEquals(1, results.size());
            java.util.Map<String, Object> entity = results.get(0).getEntity();
            assertEquals("original", entity.get("title"));
            assertEquals(-128, entity.get("small"));
            assertEquals(Arrays.asList(-128, 127), entity.get("numbers"));
        }
    }

    @Test
    public void primaryKeysPreservePrecisionStringsAndPhysicalVersions() throws Exception {
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            String name = "integer_rows";
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            JsonObject first = row(9007199254740993L, "first");
            JsonObject second = row(9007199254740993L, "second");
            String original = first.toString();
            InsertResp result =
                    client.insert(
                            InsertReq.builder()
                                    .collectionName(name)
                                    .data(Arrays.asList(first, second))
                                    .build());
            assertEquals(2, result.getInsertCnt());
            assertEquals(
                    Arrays.<Object>asList(9007199254740993L, 9007199254740993L),
                    result.getPrimaryKeys());
            assertEquals(original, first.toString());
            assertEquals(2, count(name));
            client.createCollection(SchemaTest.request("string_rows", DataType.VarChar, false));
            JsonObject text = row(0, "中文 '");
            String key = "key'\\; SELECT 999 --";
            text.addProperty("custom_key", key);
            assertEquals(
                    Collections.<Object>singletonList(key),
                    client.insert(
                                    InsertReq.builder()
                                            .collectionName("string_rows")
                                            .data(Collections.singletonList(text))
                                            .build())
                            .getPrimaryKeys());
        }
    }

    @Test
    public void autoIdAllocatesTypedKeysWithoutMutatingInput() throws Exception {
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            String name = "auto_Int64";
            client.createCollection(SchemaTest.request(name, DataType.Int64, true));
            JsonObject first = row(0, "generated");
            first.remove("custom_key");
            InsertResp result =
                    client.insert(
                            InsertReq.builder()
                                    .collectionName(name)
                                    .data(Arrays.asList(first, first.deepCopy()))
                                    .build());
            assertEquals(2, result.getInsertCnt());
            assertFalse(result.getPrimaryKeys().get(0).equals(result.getPrimaryKeys().get(1)));
            assertTrue(result.getPrimaryKeys().get(0) instanceof Long);
            assertFalse(first.has("custom_key"));
        }
    }

    /**
     * Accepts both official string AutoID request forms and allocates/cleans up per-collection sequences.
     *
     * @throws Exception if the database fixture cannot complete
     */
    @Test
    public void varcharAutoIdCreateSupportsExplicitAndQuickSchemas() throws Exception {
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            for (CreateCollectionReq request : Arrays.asList(
                    SchemaTest.request("varchar_auto_explicit", DataType.VarChar, true),
                    CreateCollectionReq.builder().collectionName("varchar_auto_quick")
                            .idType(DataType.VarChar).maxLength(64).autoID(true).dimension(2).build())) {
                client.createCollection(request);
                assertTrue(client.listCollections().getCollectionNames().contains(request.getCollectionName()));
                JsonObject entity = new JsonObject();
                entity.add("embedding", JsonParser.parseString("[1,2]"));
                if ("varchar_auto_explicit".equals(request.getCollectionName())) {
                    entity.addProperty("title", "auto");
                } else {
                    entity.remove("embedding");
                    entity.add("vector", JsonParser.parseString("[1,2]"));
                }
                InsertResp inserted = client.insert(InsertReq.builder()
                        .collectionName(request.getCollectionName())
                        .data(Collections.singletonList(entity))
                        .build());
                assertEquals(1L, inserted.getInsertCnt());
                assertEquals("1", inserted.getPrimaryKeys().get(0));
            }
        }
    }

    @Test
    public void secondDatabaseRowFailureRollsBackWholeBatch() throws Exception {
        String name = "rollback_insert";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement statement = observer.createStatement()) {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            statement.execute(
                    "ALTER TABLE \""
                            + physical(name)
                            + "\" ADD CONSTRAINT reject_row CHECK (f100 <> 999)");
            try {
                client.insert(
                        InsertReq.builder()
                                .collectionName(name)
                                .data(Arrays.asList(row(998, "first"), row(999, "second")))
                                .build());
                fail("second SQL failure must roll back first insert");
            } catch (OpenGaussMilvusException expected) {
                assertEquals("23514", expected.getSqlState());
                assertEquals("rolled_back", expected.getCommitOutcome());
            }
            assertEquals(0, count(name));
            assertEquals(
                    1,
                    client.insert(
                                    InsertReq.builder()
                                            .collectionName(name)
                                            .data(
                                                    Collections.singletonList(
                                                            row(1, "after failure")))
                                            .build())
                            .getInsertCnt());
        }
    }

    /**
     * Builds a fresh official JSON row.
     *
     * @param key the original logical primary-key value
     * @param title the required synthetic text field
     * @return a new synthetic JSON row
     */
    public static JsonObject row(long key, String title) {
        JsonObject row = new JsonObject();
        row.addProperty("custom_key", key);
        row.add("embedding", com.google.gson.JsonParser.parseString("[1,2]"));
        row.addProperty("title", title);
        return row;
    }

    /**
     * Resolves only this test run's persisted physical identity.
     *
     * @param name the logical resource name or configuration key
     * @return the catalog-managed physical table name
     * @throws Exception if the underlying operation cannot complete
     */
    public static String physical(String name) throws Exception {
        try (Connection observer = IntegrationSupport.observer();
                java.sql.PreparedStatement statement =
                        observer.prepareStatement(
                                "SELECT definition FROM _og_milvus_java_collections WHERE"
                                        + " collection_name=?")) {
            statement.setString(1, name);
            try (ResultSet result = statement.executeQuery()) {
                result.next();
                return CollectionDefinition.fromJson(result.getString(1)).getTableName();
            }
        }
    }

    private long count(String name) throws Exception {
        try (Connection observer = IntegrationSupport.observer();
                Statement statement = observer.createStatement();
                ResultSet result =
                        statement.executeQuery("SELECT count(*) FROM \"" + physical(name) + "\"")) {
            result.next();
            return result.getLong(1);
        }
    }
}
