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

import com.google.gson.Gson;
import com.google.gson.JsonObject;

import io.milvus.common.utils.Float16Utils;
import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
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
 *
 * Checks real rollback and independent-client reconstruction of low-precision fields.
 *
 * @since 0.1.0
 */
public class LowPrecisionIT {
    @Test
    public void fp16SqlFailureRestoresOldVersionAndAllowsRecovery() throws Exception {
        verifyRollback(DataType.Float16Vector, "fp16_rollback");
    }

    @Test
    public void bf16SqlFailureRestoresOldVersionAndAllowsRecovery() throws Exception {
        verifyRollback(DataType.BFloat16Vector, "bf16_rollback");
    }

    private void verifyRollback(DataType type, String name) throws Exception {
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            CreateCollectionReq request = SchemaTest.request(name, DataType.Int64, false);
            request.getCollectionSchema().getFieldSchemaList().get(1).setDataType(type);
            client.createCollection(request);
            QueryIT.load(client, name);
            client.insert(
                    InsertReq.builder()
                            .collectionName(name)
                            .data(Collections.singletonList(row(1, "old", type)))
                            .build());
            sql.execute(
                    "ALTER TABLE \""
                            + InsertIT.physical(name)
                            + "\" ADD CONSTRAINT reject_half CHECK(f102 <> 'reject')");
            OpenGaussMilvusException failure =
                    assertThrows(
                            OpenGaussMilvusException.class,
                            () ->
                                    client.upsert(
                                            UpsertReq.builder()
                                                    .collectionName(name)
                                                    .data(
                                                            Arrays.asList(
                                                                    row(1, "new", type),
                                                                    row(2, "reject", type)))
                                                    .build()));
            assertEquals("23514", failure.getSqlState());
            assertEquals("rolled_back", failure.getCommitOutcome());
            verifyReopened(name);
            assertEquals(
                    1L,
                    client.upsert(
                                    UpsertReq.builder()
                                            .collectionName(name)
                                            .data(
                                                    Collections.singletonList(
                                                            row(1, "recovered", type)))
                                            .build())
                            .getUpsertCnt());
        }
    }

    private void verifyReopened(String name) {
        try (OpenGaussMilvusClient reader = IntegrationSupport.client()) {
            java.util.Map<String, Object> value =
                    reader.get(
                                    GetReq.builder()
                                            .collectionName(name)
                                            .ids(Collections.singletonList(1L))
                                            .outputFields(Arrays.asList("title", "embedding"))
                                            .build())
                            .getQueryResults()
                            .get(0)
                            .getEntity();
            assertEquals("old", value.get("title"));
            ByteBuffer returned = ByteBuffer.class.cast(value.get("embedding"));
            assertEquals(4, returned.limit());
        }
    }

    private JsonObject row(long id, String title, DataType type) {
        JsonObject row = InsertIT.row(id, title);
        ByteBuffer bytes =
                type == DataType.Float16Vector
                        ? Float16Utils.f32VectorToFp16Buffer(Arrays.asList(1.1F, 2.2F))
                        : Float16Utils.f32VectorToBf16Buffer(Arrays.asList(1.1F, 2.2F));
        row.add("embedding", new Gson().toJsonTree(bytes.array()));
        return row;
    }
}
