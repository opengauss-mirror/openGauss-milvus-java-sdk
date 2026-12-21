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

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.GetCollectionStatsReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.UpsertReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.SchemaTest;

import java.nio.ByteBuffer;
import java.sql.Connection;
import java.sql.Statement;
import java.util.Arrays;
import java.util.Collections;

/**
 * Checks actual binary SQL failure rollback without losing leading zero bytes.
 *
 * @since 0.1.0
 */
public class BinaryIT {
    @Test
    public void secondSqlFailureRestoresOldBinaryAndIndexState() throws Exception {
        String name = "binary_rollback";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            client.createCollection(request(name));
            client.insert(
                    InsertReq.builder()
                            .collectionName(name)
                            .data(Collections.singletonList(row(1, "old", "[0,1]")))
                            .build());
            sql.execute(
                    "ALTER TABLE \""
                            + InsertIT.physical(name)
                            + "\" ADD CONSTRAINT reject_binary CHECK(f100 <> 9)");
            OpenGaussMilvusException failure =
                    assertThrows(
                            OpenGaussMilvusException.class,
                            () ->
                                    client.upsert(
                                            UpsertReq.builder()
                                                    .collectionName(name)
                                                    .data(
                                                            Arrays.asList(
                                                                    row(1, "new", "[-128,0]"),
                                                                    row(9, "reject", "[0,3]")))
                                                    .build()));
            assertEquals("23514", failure.getSqlState());
            assertEquals("rolled_back", failure.getCommitOutcome());
            assertEquals(
                    1L,
                    client.getCollectionStats(
                                    GetCollectionStatsReq.builder().collectionName(name).build())
                            .getNumOfEntities()
                            .longValue());
            verifyReopened(name);
        }
    }

    private void verifyReopened(String name) {
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            java.util.Map<String, Object> entity =
                    client.get(
                                    GetReq.builder()
                                            .collectionName(name)
                                            .ids(Collections.singletonList(1L))
                                            .outputFields(Arrays.asList("title", "embedding"))
                                            .build())
                            .getQueryResults()
                            .get(0)
                            .getEntity();
            assertEquals("old", entity.get("title"));
            ByteBuffer vector = ByteBuffer.class.cast(entity.get("embedding"));
            assertEquals(2, vector.limit());
            assertEquals(0, vector.get(0));
            assertEquals(1, vector.get(1));
        }
    }

    private CreateCollectionReq request(String name) {
        CreateCollectionReq request = SchemaTest.request(name, DataType.Int64, false);
        request.getCollectionSchema()
                .getFieldSchemaList()
                .get(1)
                .setDataType(DataType.BinaryVector);
        request.getCollectionSchema().getFieldSchemaList().get(1).setDimension(16);
        request.setIndexParams(
                Collections.singletonList(
                        IndexParam.builder()
                                .fieldName("embedding")
                                .indexType(IndexParam.IndexType.BIN_FLAT)
                                .metricType(IndexParam.MetricType.HAMMING)
                                .build()));
        return request;
    }

    private JsonObject row(long id, String title, String bytes) {
        JsonObject row = InsertIT.row(id, title);
        row.add("embedding", JsonParser.parseString(bytes));
        return row;
    }
}
