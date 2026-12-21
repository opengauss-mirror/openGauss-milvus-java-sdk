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

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.TruncateCollectionReq;
import io.milvus.v2.service.vector.request.DeleteReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.Statement;
import java.util.Arrays;
import java.util.Collections;

/**
 * Real mutation rollback and sequence preservation checks.
 *
 * @since 0.1.0
 */
public class DeleteIT {
    @Test
    public void emptyIdsDoNotDeleteRows() {
        String name = "delete_empty_ids";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            prepare(client, name, false);
            client.insert(InsertReq.builder().collectionName(name)
                    .data(Collections.singletonList(InsertIT.row(1, "kept"))).build());
            assertThrows(OpenGaussMilvusException.class, () -> client.delete(
                    DeleteReq.builder().collectionName(name).ids(Collections.emptyList()).build()));
            assertEquals(1, visible(client, name));
        }
    }

    @Test
    public void realRowConstraintFailureRollsBackWholeRetirement() throws Exception {
        String name = "delete_row_rollback";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            prepare(client, name, false);
            client.insert(
                    InsertReq.builder()
                            .collectionName(name)
                            .data(
                                    Arrays.asList(
                                            InsertIT.row(1, "first"), InsertIT.row(2, "second")))
                            .build());
            client.delete(
                    DeleteReq.builder()
                            .collectionName(name)
                            .ids(Collections.<Object>singletonList(999L))
                            .build());
            sql.execute(
                    "ALTER TABLE \""
                            + InsertIT.physical(name)
                            + "\" ADD CONSTRAINT reject_retire CHECK (NOT \"_og_deleted\" OR f100 <>"
                            + " 2)");
            OpenGaussMilvusException failure =
                    assertThrows(
                            OpenGaussMilvusException.class,
                            () ->
                                    client.delete(
                                            DeleteReq.builder()
                                                    .collectionName(name)
                                                    .ids(Arrays.<Object>asList(1L, 2L))
                                                    .build()));
            assertEquals("23514", failure.getSqlState());
            assertEquals("rolled_back", failure.getCommitOutcome());
            assertEquals(2, visible(client, name));
            assertEquals(
                    2,
                    client.query(QueryReq.builder().collectionName(name).limit(10).build())
                            .getQueryResults()
                            .size());
        }
    }

    @Test
    public void truncateForeignKeyFailurePreservesEveryRow() throws Exception {
        String name = "truncate_rollback";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            prepare(client, name, false);
            client.insert(
                    InsertReq.builder()
                            .collectionName(name)
                            .data(
                                    Arrays.asList(
                                            InsertIT.row(1, "first"), InsertIT.row(2, "second")))
                            .build());
            String table = InsertIT.physical(name);
            sql.execute(
                    "CREATE TABLE protect_truncate(row_id BIGINT REFERENCES \""
                            + table
                            + "\"(\"_og_row_id\"))");
            try {
                sql.execute(
                        "INSERT INTO protect_truncate SELECT \"_og_row_id\" FROM \""
                                + table
                                + "\" LIMIT 1");
                OpenGaussMilvusException failure =
                        assertThrows(
                                OpenGaussMilvusException.class,
                                () ->
                                        client.truncateCollection(
                                                TruncateCollectionReq.builder()
                                                        .collectionName(name)
                                                        .build()));
                assertEquals("23503", failure.getSqlState());
                assertEquals("rolled_back", failure.getCommitOutcome());
                assertEquals(2, visible(client, name));
            } finally {
                sql.execute("DROP TABLE protect_truncate");
            }
        }
    }

    private static void prepare(OpenGaussMilvusClient client, String name, boolean hasAutoId) {
        CreateCollectionReq request = SchemaTest.request(name, DataType.Int64, hasAutoId);
        request.setIndexParams(
                Collections.singletonList(
                        IndexParam.builder()
                                .fieldName("embedding")
                                .indexType(IndexParam.IndexType.FLAT)
                                .metricType(IndexParam.MetricType.L2)
                                .build()));
        client.createCollection(request);
    }

    private static long visible(OpenGaussMilvusClient client, String name) {
        return Number.class
                .cast(
                        client.query(
                                        QueryReq.builder()
                                                .collectionName(name)
                                                .outputFields(Collections.singletonList("count(*)"))
                                                .build())
                                .getQueryResults()
                                .get(0)
                                .getEntity()
                                .get("count(*)"))
                .longValue();
    }
}
