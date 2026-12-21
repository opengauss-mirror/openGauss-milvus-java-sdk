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

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.SearchResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.Statement;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Verifies one database snapshot across all query positions, using actual concurrent SQL writes.
 *
 * @since 0.1.0
 */
public class BatchSearchIT {
    @Test
    public void laterQueryPositionsKeepTheFirstSearchStatementSnapshot() throws Exception {
        String name = "batch_snapshot";
        AtomicReference<String> target = new AtomicReference<>();
        try (Connection writer = IntegrationSupport.observer()) {
            SearchSqlTrace trace =
                    new SearchSqlTrace(() -> updateAfterFirstRead(writer, target.get()));
            try (OpenGaussMilvusClient client = TestConnections.client(trace)) {
                client.createCollection(SchemaTest.request(name, DataType.Int64, false));
                target.set(InsertIT.physical(name));
                JsonObject first = InsertIT.row(1L, "original");
                first.add("embedding", JsonParser.parseString("[1,0]"));
                JsonObject second = InsertIT.row(2L, "other");
                second.add("embedding", JsonParser.parseString("[5,0]"));
                client.insert(
                        InsertReq.builder()
                                .collectionName(name)
                                .data(Arrays.asList(first, second))
                                .build());
                QueryIT.load(client, name);
                SearchResp response =
                        client.search(
                                SearchReq.builder()
                                        .collectionName(name)
                                        .data(
                                                Arrays.asList(
                                                        new FloatVec(Arrays.asList(0F, 0F)),
                                                        new FloatVec(Arrays.asList(0F, 0F))))
                                        .limit(1)
                                        .build());
                assertEquals(2, response.getSearchResults().size());
                assertEquals(1L, response.getSearchResults().get(0).get(0).getId());
                assertEquals(1L, response.getSearchResults().get(1).get(0).getId());
                assertEquals(
                        2L,
                        client.search(
                                        SearchReq.builder()
                                                .collectionName(name)
                                                .data(
                                                        java.util.Collections.singletonList(
                                                                new FloatVec(
                                                                        Arrays.asList(0F, 0F))))
                                                .limit(1)
                                                .build())
                                .getSearchResults()
                                .get(0)
                                .get(0)
                                .getId());
            }
        }
    }

    private static void updateAfterFirstRead(Connection writer, String table) {
        try (Statement statement = writer.createStatement()) {
            statement.executeUpdate(
                    "UPDATE \"" + table + "\" SET f101='[10,0]'::vector(2) WHERE f100=1");
        } catch (java.sql.SQLException failure) {
            throw new IllegalStateException(failure);
        }
    }
}
