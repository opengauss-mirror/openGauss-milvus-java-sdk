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


import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;

import java.util.Arrays;

/**
 * Real filtered reads preserve bound values and share their predicate with search.
 *
 * @since 0.1.0
 */
public class FilterIT {
    @Test
    public void divisionByZeroRollsBackTheQuery() {
        String name = "filtered_arithmetic";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            prepare(client, name);
            OpenGaussMilvusException divisionByZero = assertThrows(OpenGaussMilvusException.class,
                    () -> client.query(QueryReq.builder().collectionName(name)
                            .filter("age / 0 == 1").limit(10).build()));
            assertEquals("22012", divisionByZero.getSqlState());
            assertEquals("rolled_back", divisionByZero.getCommitOutcome());
        }
    }

    @Test
    public void nullsEmptyMembershipAndInvalidExpressionsDoNotBecomeFullScans() {
        String name = "filtered_empty";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            prepare(client, name);
            assertEquals(
                    2,
                    client.query(
                                    QueryReq.builder()
                                            .collectionName(name)
                                            .limit(10)
                                            .filter("optional is null")
                                            .build())
                            .getQueryResults()
                            .size());
            assertEquals(
                    0,
                    client.query(
                                    QueryReq.builder()
                                            .collectionName(name)
                                            .limit(10)
                                            .filter("custom_key in []")
                                            .build())
                            .getQueryResults()
                            .size());
            assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            client.query(
                                    QueryReq.builder()
                                            .collectionName(name)
                                            .limit(10)
                                            .filter("custom_key == 1; DROP TABLE x")
                                            .build()));
            assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            client.query(
                                    QueryReq.builder()
                                            .collectionName(name)
                                            .limit(10)
                                            .filter("unknown == 1")
                                            .build()));
            assertEquals(
                    2,
                    client.query(QueryReq.builder().collectionName(name).limit(10).build())
                            .getQueryResults()
                            .size());
        }
    }

    private void prepare(OpenGaussMilvusClient client, String name) {
        client.createCollection(ScalarFixtures.schema(name));
        client.insert(InsertReq.builder().collectionName(name).data(Arrays.asList(
                ScalarFixtures.row(1, "first", 21, true),
                ScalarFixtures.row(2, "x' OR TRUE --", 35, false))).build());
        QueryIT.load(client, name);
    }
}
