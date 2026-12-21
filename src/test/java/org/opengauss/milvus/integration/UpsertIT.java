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

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.GetCollectionStatsReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.UpsertReq;
import io.milvus.v2.service.vector.response.UpsertResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.Statement;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Real complete replacement validates batches before retirement and rolls back SQL failures.
 *
 * @since 0.1.0
 */
public class UpsertIT {
    @Test
    public void oldAndNewKeysKeepInputOrderAndPhysicalHistory() {
        String name = "upsert_order";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            prepare(client, name);
            List<JsonObject> input =
                    Arrays.asList(InsertIT.row(2, "new"), InsertIT.row(1, "updated"));
            String before = input.toString();
            UpsertResp result =
                    client.upsert(UpsertReq.builder().collectionName(name).data(input).build());
            assertEquals(2, result.getUpsertCnt());
            assertEquals(Arrays.<Object>asList(2L, 1L), result.getPrimaryKeys());
            assertEquals(before, input.toString());
            assertEquals("updated", title(client, name, 1L));
            assertEquals("new", title(client, name, 2L));
            assertEquals(
                    3L,
                    client.getCollectionStats(
                                    GetCollectionStatsReq.builder().collectionName(name).build())
                            .getNumOfEntities()
                            .longValue());
            assertEquals(
                    0L,
                    client.upsert(
                                    UpsertReq.builder()
                                            .collectionName(name)
                                            .data(Collections.emptyList())
                                            .build())
                            .getUpsertCnt());
        }
        try (OpenGaussMilvusClient reopened = IntegrationSupport.client()) {
            assertEquals("updated", title(reopened, name, 1L));
            reopened.close();
            assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            reopened.upsert(
                                    UpsertReq.builder()
                                            .collectionName(name)
                                            .data(Collections.emptyList())
                                            .build()));
        }
    }

    @Test
    public void invalidLaterRowAndDuplicateKeyBatchDoNotRetireOldData() {
        String name = "upsert_validation";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            prepare(client, name);
            JsonObject invalid = InsertIT.row(2, "missingVector");
            invalid.remove("embedding");
            assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            client.upsert(
                                    UpsertReq.builder()
                                            .collectionName(name)
                                            .data(Arrays.asList(InsertIT.row(1, "new"), invalid))
                                            .build()));
            OpenGaussMilvusException duplicate =
                    assertThrows(
                            OpenGaussMilvusException.class,
                            () ->
                                    client.upsert(
                                            UpsertReq.builder()
                                                    .collectionName(name)
                                                    .data(
                                                            Arrays.asList(
                                                                    InsertIT.row(1, "one"),
                                                                    InsertIT.row(1, "two")))
                                                    .build()));
            assertTrue(duplicate.getMessage().contains("Duplicate"));
            assertEquals("old", title(client, name, 1L));
            assertEquals(
                    1L,
                    client.getCollectionStats(
                                    GetCollectionStatsReq.builder().collectionName(name).build())
                            .getNumOfEntities()
                            .longValue());
        }
    }

    @Test
    public void secondSqlInsertFailureRollsBackRetirementMigrationAndFirstInsert()
            throws Exception {
        String name = "upsert_rollback";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            prepare(client, name);
            sql.execute(
                    "ALTER TABLE \""
                            + InsertIT.physical(name)
                            + "\" ADD CONSTRAINT reject_upsert CHECK(f102 <> 'reject')");
            OpenGaussMilvusException failure =
                    assertThrows(
                            OpenGaussMilvusException.class,
                            () ->
                                    client.upsert(
                                            UpsertReq.builder()
                                                    .collectionName(name)
                                                    .data(
                                                            Arrays.asList(
                                                                    InsertIT.row(1, "updated"),
                                                                    InsertIT.row(2, "reject")))
                                                    .build()));
            assertEquals("23514", failure.getSqlState());
            assertEquals("rolled_back", failure.getCommitOutcome());
            assertEquals("old", title(client, name, 1L));
            assertEquals(
                    1L,
                    client.getCollectionStats(
                                    GetCollectionStatsReq.builder().collectionName(name).build())
                            .getNumOfEntities()
                            .longValue());
            assertEquals(
                    1L,
                    client.upsert(
                                    UpsertReq.builder()
                                            .collectionName(name)
                                            .data(
                                                    Collections.singletonList(
                                                            InsertIT.row(1, "afterFailure")))
                                            .build())
                            .getUpsertCnt());
            assertEquals("afterFailure", title(client, name, 1L));
        }
    }

    private static void prepare(OpenGaussMilvusClient client, String name) {
        CreateCollectionReq request = SchemaTest.request(name, DataType.Int64, false);
        request.setIndexParams(
                Collections.singletonList(
                        IndexParam.builder()
                                .fieldName("embedding")
                                .indexType(IndexParam.IndexType.FLAT)
                                .metricType(IndexParam.MetricType.L2)
                                .build()));
        client.createCollection(request);
        client.insert(
                InsertReq.builder()
                        .collectionName(name)
                        .data(Collections.singletonList(InsertIT.row(1, "old")))
                        .build());
    }

    private static String title(OpenGaussMilvusClient client, String name, long key) {
        return String.class.cast(
                client.query(
                                QueryReq.builder()
                                        .collectionName(name)
                                        .ids(Collections.<Object>singletonList(key))
                                        .outputFields(Collections.singletonList("title"))
                                        .build())
                        .getQueryResults()
                        .get(0)
                        .getEntity()
                        .get("title"));
    }
}
