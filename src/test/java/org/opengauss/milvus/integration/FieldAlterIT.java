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

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.AddCollectionFieldReq;
import io.milvus.v2.service.collection.request.AlterCollectionFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.DescribeCollectionReq;
import io.milvus.v2.service.collection.request.DropCollectionFieldReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.Arrays;
import java.util.Collections;

/**
 * Verifies physical DDL and historical row rollback together with schema metadata.
 *
 * @since 0.1.0
 */
public class FieldAlterIT {
    @Test
    public void rejectedMetadataRollsBackAddedColumnAndDefaultBackfill() throws Exception {
        String name = "add_field_rollback";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            prepare(client, name);
            String table = InsertIT.physical(name);
            sql.execute(
                    "ALTER TABLE _og_milvus_collections ADD CONSTRAINT reject_field_add CHECK"
                            + " (name <> 'add_field_rollback' OR "
                            + " COALESCE(definition::jsonb->'sql'->>'schemaRevision',"
                            + " definition::jsonb->>'schemaRevision')='1')");
            try {
                OpenGaussMilvusException failed =
                        assertThrows(
                                OpenGaussMilvusException.class,
                                () ->
                                        client.addCollectionField(
                                                AddCollectionFieldReq.builder()
                                                        .collectionName(name)
                                                        .fieldName("added")
                                                        .dataType(DataType.Int64)
                                                        .defaultValue(7L)
                                                        .build()));
                assertEquals("23514", failed.getSqlState());
                assertEquals("rolled_back", failed.getCommitOutcome());
                assertEquals(0, columns(sql, table, "f103"));
                assertEquals(
                        Integer.valueOf(1),
                        client.describeCollection(
                                        DescribeCollectionReq.builder()
                                                .collectionName(name)
                                                .build())
                                .getSchemaVersion());
                assertEquals(3, count(sql, table));
            } finally {
                sql.execute(
                        "ALTER TABLE _og_milvus_collections DROP CONSTRAINT reject_field_add");
            }
        }
    }

    @Test
    public void rejectedMetadataRestoresDroppedColumnAndValues() throws Exception {
        String name = "drop_field_rollback";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            prepareRetiredRows(client, name, sql);
            client.addCollectionField(
                    AddCollectionFieldReq.builder()
                            .collectionName(name)
                            .fieldName("added")
                            .dataType(DataType.Int64)
                            .defaultValue(7L)
                            .build());
            String table = InsertIT.physical(name);
            assertEquals(3, scalar(sql, "SELECT count(*) FROM \"" + table + "\" WHERE f103=7"));
            sql.execute(
                    "ALTER TABLE _og_milvus_collections ADD CONSTRAINT reject_field_drop CHECK"
                            + " (name <> 'drop_field_rollback' OR "
                            + " COALESCE(definition::jsonb->'sql'->>'schemaRevision',"
                            + " definition::jsonb->>'schemaRevision')='2')");
            try {
                OpenGaussMilvusException failed =
                        assertThrows(
                                OpenGaussMilvusException.class,
                                () ->
                                        client.dropCollectionField(
                                                DropCollectionFieldReq.builder()
                                                        .collectionName(name)
                                                        .fieldName("added")
                                                        .build()));
                assertEquals("23514", failed.getSqlState());
                assertEquals("rolled_back", failed.getCommitOutcome());
                assertEquals(1, columns(sql, table, "f103"));
                assertEquals(3, scalar(sql, "SELECT count(*) FROM \"" + table + "\" WHERE f103=7"));
            } finally {
                sql.execute(
                        "ALTER TABLE _og_milvus_collections DROP CONSTRAINT"
                                + " reject_field_drop");
            }
        }
        try (OpenGaussMilvusClient reopened = IntegrationSupport.client()) {
            assertTrue(
                    reopened.describeCollection(
                                    DescribeCollectionReq.builder().collectionName(name).build())
                            .getFieldNames()
                            .contains("added"));
        }
    }

    @Test
    public void rejectedMetadataPreservesTextStorageAndLogicalWidth() throws Exception {
        String name = "widen_field_rollback";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            prepare(client, name);
            client.addCollectionField(
                    AddCollectionFieldReq.builder()
                            .collectionName(name)
                            .fieldName("added")
                            .dataType(DataType.VarChar)
                            .maxLength(16)
                            .isNullable(true)
                            .build());
            String table = InsertIT.physical(name);
            sql.execute(
                    "ALTER TABLE _og_milvus_collections ADD CONSTRAINT reject_field_widen"
                        + " CHECK (name <> 'widen_field_rollback' OR "
                        + " COALESCE(definition::jsonb->'sql'->>'schemaRevision',"
                        + " definition::jsonb->>'schemaRevision')='2')");
            try {
                OpenGaussMilvusException failed =
                        assertThrows(
                                OpenGaussMilvusException.class,
                                () ->
                                        client.alterCollectionField(
                                                AlterCollectionFieldReq.builder()
                                                        .collectionName(name)
                                                        .fieldName("added")
                                                        .property("max_length", "32")
                                                        .build()));
                assertEquals("23514", failed.getSqlState());
                assertEquals("rolled_back", failed.getCommitOutcome());
                assertEquals(
                        1,
                        scalar(sql, "SELECT count(*) FROM pg_attribute WHERE attrelid='" + table
                                + "'::regclass AND attname='f103' AND atttypid='text'::regtype"));
                assertEquals(16, org.opengauss.milvus.schema.CollectionDefinition
                        .fromJson(definition(sql, name)).field("added").getMaxLength());
            } finally {
                sql.execute(
                        "ALTER TABLE _og_milvus_collections DROP CONSTRAINT"
                                + " reject_field_widen");
            }
        }
    }

    @Test
    public void externalViewProtectsFieldAndShrinkingNeverChangesMetadata() throws Exception {
        String name = "field_dependency";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            prepare(client, name);
            String table = InsertIT.physical(name);
            sql.execute("CREATE VIEW field_external_view AS SELECT f102 FROM \"" + table + "\"");
            try {
                assertThrows(
                        OpenGaussMilvusException.class,
                        () ->
                                client.dropCollectionField(
                                        DropCollectionFieldReq.builder()
                                                .collectionName(name)
                                                .fieldName("title")
                                                .build()));
                assertThrows(
                        OpenGaussMilvusException.class,
                        () ->
                                client.alterCollectionField(
                                        AlterCollectionFieldReq.builder()
                                                .collectionName(name)
                                                .fieldName("title")
                                                .property("max_length", "8")
                                                .build()));
                client.alterCollectionField(
                        AlterCollectionFieldReq.builder().collectionName(name)
                                .fieldName("title").property("max_length", "128").build());
                assertEquals(
                        Integer.valueOf(1),
                        client.describeCollection(
                                        DescribeCollectionReq.builder()
                                                .collectionName(name)
                                                .build())
                                .getSchemaVersion());
                assertEquals(3, count(sql, table));
            } finally {
                sql.execute("DROP VIEW field_external_view");
            }
        }
    }

    @Test
    public void externalScalarIndexIsNotImplicitlyDroppedWithItsColumn() throws Exception {
        String name = "field_index_protected";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            prepare(client, name);
            sql.execute(
                    "CREATE INDEX external_scalar_index ON \""
                            + InsertIT.physical(name)
                            + "\" (f102)");
            try {
                assertThrows(
                        OpenGaussMilvusException.class,
                        () ->
                                client.dropCollectionField(
                                        DropCollectionFieldReq.builder()
                                                .collectionName(name)
                                                .fieldName("title")
                                                .build()));
                assertTrue(
                        client.describeCollection(
                                        DescribeCollectionReq.builder()
                                                .collectionName(name)
                                                .build())
                                .getFieldNames()
                                .contains("title"));
            } finally {
                sql.execute("DROP INDEX IF EXISTS external_scalar_index");
            }
        }
    }

    @Test
    public void declaredFieldCannotShadowExistingDynamicValues() {
        String name = "field_dynamic_protection";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            io.milvus.v2.service.collection.request.CreateCollectionReq request =
                    SchemaTest.request(name, DataType.Int64, false);
            request.getCollectionSchema().setEnableDynamicField(true);
            client.createCollection(request);
            QueryIT.load(client, name);
            com.google.gson.JsonObject row = InsertIT.row(1, "dynamic");
            row.addProperty("shadow", "keep this value");
            client.insert(
                    InsertReq.builder()
                            .collectionName(name)
                            .data(Collections.singletonList(row))
                            .build());
            assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            client.addCollectionField(
                                    AddCollectionFieldReq.builder()
                                            .collectionName(name)
                                            .fieldName("shadow")
                                            .dataType(DataType.VarChar)
                                            .maxLength(32)
                                            .isNullable(true)
                                            .build()));
            assertEquals(
                    "keep this value",
                    client.query(
                                    QueryReq.builder()
                                            .collectionName(name)
                                            .ids(Collections.singletonList(1L))
                                            .outputFields(Collections.singletonList("shadow"))
                                            .build())
                            .getQueryResults()
                            .get(0)
                            .getEntity()
                            .get("shadow"));
        }
    }

    @Test
    public void addFieldRejectsStructFieldsBeforeDdlAndPreservesValidAdd() throws Exception {
        String name = "add_field_struct_rejected";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            prepare(client, name);
            String before = definition(sql, name);
            AddCollectionFieldReq request = AddCollectionFieldReq.builder().collectionName(name)
                    .fieldName("added").dataType(DataType.Int64).isNullable(true).defaultValue(7L)
                    .structFields(Collections.singletonList(CreateCollectionReq.FieldSchema.builder()
                            .name("nested").dataType(DataType.Int64).build()))
                    .build();
            OpenGaussMilvusException failed = assertThrows(OpenGaussMilvusException.class,
                    () -> client.addCollectionField(request));
            assertEquals(io.milvus.v2.exception.ErrorCode.INVALID_PARAMS, failed.getErrorCode());
            assertEquals("not_started", failed.getCommitOutcome());
            assertEquals(before, definition(sql, name));
            String table = InsertIT.physical(name);
            assertEquals(0, columns(sql, table, "f103"));
            assertEquals(3, count(sql, table));
            request.setStructFields(AddCollectionFieldReq.builder().build().getStructFields());
            client.addCollectionField(request);
            assertEquals(1, columns(sql, table, "f103"));
            assertEquals(3, scalar(sql, "SELECT count(*) FROM \"" + table + "\" WHERE f103=7"));
        }
    }

    private String definition(Statement sql, String name) throws Exception {
        try (ResultSet rows = sql.executeQuery("SELECT definition FROM _og_milvus_collections"
                + " WHERE name='" + name + "'")) {
            rows.next();
            return rows.getString(1);
        }
    }

    private void prepareRetiredRows(OpenGaussMilvusClient client, String name, Statement sql) throws Exception {
        prepare(client, name);
        client.delete(
                io.milvus.v2.service.vector.request.DeleteReq.builder()
                        .collectionName(name).ids(Collections.singletonList(1L)).build());
        assertEquals(3, count(sql, InsertIT.physical(name)));
        assertEquals(1, client.query(QueryReq.builder().collectionName(name).limit(10).build())
                .getQueryResults().size());
        assertEquals(1, client.query(QueryReq.builder().collectionName(name)
                        .filter("custom_key == 2").limit(10).build()).getQueryResults().size());
    }

    private void prepare(OpenGaussMilvusClient client, String name) {
        client.createCollection(SchemaTest.request(name, DataType.Int64, false));
        QueryIT.load(client, name);
        client.insert(
                InsertReq.builder()
                        .collectionName(name)
                        .data(
                                Arrays.asList(
                                        InsertIT.row(1, "old"),
                                        InsertIT.row(1, "latest"),
                                        InsertIT.row(2, "second")))
                        .build());
    }

    private int count(Statement sql, String table) throws Exception {
        return scalar(sql, "SELECT count(*) FROM \"" + table + "\"");
    }

    private int columns(Statement sql, String table, String column) throws Exception {
        return scalar(
                sql,
                "SELECT count(*) FROM pg_attribute WHERE attrelid='"
                        + table
                        + "'::regclass AND attname='"
                        + column
                        + "' AND NOT attisdropped");
    }

    private int scalar(Statement sql, String command) throws Exception {
        try (ResultSet rows = sql.executeQuery(command)) {
            rows.next();
            return rows.getInt(1);
        }
    }
}
