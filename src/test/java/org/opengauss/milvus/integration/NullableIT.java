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
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import com.google.gson.JsonNull;
import com.google.gson.JsonObject;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.DescribeCollectionReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.FloatVec;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.Arrays;
import java.util.Collections;
import java.util.Map;

/**
 * Real SQL NULL, persisted scalar defaults and batch atomicity.
 *
 * @since 0.1.0
 */
public class NullableIT {
    @Test
    public void missingNullAndExplicitValuesSurviveReopening() throws Exception {
        String name = "nullable_rows";
        CreateCollectionReq request = request(name);
        JsonObject missing = InsertIT.row(1, "missing");
        JsonObject explicit = InsertIT.row(2, "explicit");
        explicit.add("optional", JsonNull.INSTANCE);
        explicit.add("flag", JsonNull.INSTANCE);
        explicit.addProperty("zero", 7);
        explicit.addProperty("large", 11L);
        String original = explicit.toString();
        writeRows(name, request, missing, explicit);
        assertEquals(original, explicit.toString());
        verifyReopened(name);
        verifyPhysical(name);
    }

    @Test
    public void missingRequiredOrUnknownLastRowLeavesBatchEmpty() throws Exception {
        String name = "nullable_atomic";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            client.createCollection(request(name));
            JsonObject bad = InsertIT.row(2, "required");
            bad.remove("title");
            assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            client.insert(
                                    InsertReq.builder()
                                            .collectionName(name)
                                            .data(Arrays.asList(InsertIT.row(1, "valid"), bad))
                                            .build()));
            bad.addProperty("title", "required");
            bad.addProperty("unknown", 1);
            assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            client.insert(
                                    InsertReq.builder()
                                            .collectionName(name)
                                            .data(Arrays.asList(InsertIT.row(1, "valid"), bad))
                                            .build()));
            try (Connection observer = IntegrationSupport.observer();
                    Statement sql = observer.createStatement();
                    ResultSet rows =
                            sql.executeQuery(
                                    "SELECT count(*) FROM "
                                            + org.opengauss.milvus.metadata.PersistentCatalog.quote(
                                                    InsertIT.physical(name)))) {
                rows.next();
                assertEquals(0L, rows.getLong(1));
            }
        }
    }

    private CreateCollectionReq request(String name) {
        CreateCollectionReq request = SchemaTest.request(name, DataType.Int64, false);
        request.getCollectionSchema()
                .addField(
                        AddFieldReq.builder()
                                .fieldName("optional")
                                .dataType(DataType.Int64)
                                .isNullable(true)
                                .build());
        request.getCollectionSchema()
                .addField(
                        AddFieldReq.builder()
                                .fieldName("flag")
                                .dataType(DataType.Bool)
                                .isNullable(true)
                                .defaultValue(false)
                                .build());
        request.getCollectionSchema()
                .addField(
                        AddFieldReq.builder()
                                .fieldName("zero")
                                .dataType(DataType.Int64)
                                .defaultValue(0L)
                                .build());
        request.getCollectionSchema()
                .addField(
                        AddFieldReq.builder()
                                .fieldName("large")
                                .dataType(DataType.Int64)
                                .defaultValue(9007199254740993L)
                                .build());
        return request;
    }

    private void writeRows(
            String name, CreateCollectionReq request, JsonObject missing, JsonObject explicit) {
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            client.createCollection(request);
            client.insert(
                    InsertReq.builder()
                            .collectionName(name)
                            .data(Arrays.asList(missing, explicit))
                            .build());
            QueryIT.load(client, name);
        }
    }

    private void verifyReopened(String name) {
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            Map<String, Object> first =
                    client.get(
                                    GetReq.builder()
                                            .collectionName(name)
                                            .ids(Collections.<Object>singletonList(1L))
                                            .build())
                            .getQueryResults()
                            .get(0)
                            .getEntity();
            assertTrue(first.containsKey("optional"));
            assertNull(first.get("optional"));
            assertEquals(false, first.get("flag"));
            assertEquals(0L, first.get("zero"));
            assertEquals(9007199254740993L, first.get("large"));
            verifySecond(client, name);
            CreateCollectionReq.CollectionSchema described =
                    client.describeCollection(
                                    DescribeCollectionReq.builder().collectionName(name).build())
                            .getCollectionSchema();
            assertTrue(described.getFieldSchemaList().get(3).getIsNullable());
            assertEquals(
                    9007199254740993L, described.getFieldSchemaList().get(6).getDefaultValue());
            Map<String, Object> entity =
                    client.search(
                                    SearchReq.builder()
                                            .collectionName(name)
                                            .data(
                                                    Collections.singletonList(
                                                            new FloatVec(Arrays.asList(1F, 2F))))
                                            .outputFields(
                                                    Arrays.asList("optional", "flag", "large"))
                                            .limit(1)
                                            .build())
                            .getSearchResults()
                            .get(0)
                            .get(0)
                            .getEntity();
            assertNull(entity.get("optional"));
            assertEquals(false, entity.get("flag"));
        }
    }

    private void verifyPhysical(String name) throws Exception {
        try (Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement();
                ResultSet rows =
                        sql.executeQuery(
                                "SELECT f103 IS NULL,f104,f105,f106 FROM "
                                        + org.opengauss.milvus.metadata.PersistentCatalog.quote(
                                                InsertIT.physical(name))
                                        + " WHERE f100=1")) {
            rows.next();
            assertTrue(rows.getBoolean(1));
            assertFalse(rows.getBoolean(2));
            assertEquals(0L, rows.getLong(3));
            assertEquals(9007199254740993L, rows.getLong(4));
        }
    }

    private void verifySecond(OpenGaussMilvusClient client, String name) {
        Map<String, Object> second =
                client.get(
                                GetReq.builder()
                                        .collectionName(name)
                                        .ids(Collections.<Object>singletonList(2L))
                                        .build())
                        .getQueryResults()
                        .get(0)
                        .getEntity();
        assertEquals(7L, second.get("zero"));
        assertEquals(11L, second.get("large"));
        assertEquals(false, second.get("flag"));
    }
}
