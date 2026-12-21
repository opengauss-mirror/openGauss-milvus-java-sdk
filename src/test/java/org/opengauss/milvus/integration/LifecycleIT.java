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
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryIteratorReq;
import io.milvus.v2.service.vector.request.SearchIteratorReqV2;
import io.milvus.v2.service.vector.request.data.FloatVec;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.iterator.OpenGaussQueryIterator;
import org.opengauss.milvus.iterator.OpenGaussSearchIterator;
import org.opengauss.milvus.schema.SchemaTest;

import java.nio.file.Files;
import java.nio.file.Paths;
import java.sql.Connection;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.Arrays;
import java.util.Collections;
import java.util.concurrent.TimeUnit;

/**
 * Verifies Linux process descriptors, async workers and real sessions return to warmed baselines.
 *
 * @since 0.1.0
 */
public class LifecycleIT {
    @Test
    public void repeatedClientCloseReleasesOwnedWorkersCursorsAndDescriptors() throws Exception {
        exercise("lifecycle_warm");
        long baselineDescriptors = descriptors();
        long baselineWorkers = workers();
        long baselineSessions = sessions();
        for (int iteration = 0; iteration < 10; iteration++) {
            exercise("lifecycle_repeat_" + iteration);
        }
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3);
        do {
            if (workers() == baselineWorkers
                    && sessions() == baselineSessions
                    && descriptors() <= baselineDescriptors) {
                ReportOutput.line(
                        "Lifecycle baseline/after: workers="
                                + baselineWorkers
                                + "/"
                                + workers()
                                + ",sessions="
                                + baselineSessions
                                + "/"
                                + sessions()
                                + ",descriptors="
                                + baselineDescriptors
                                + "/"
                                + descriptors());
                return;
            }
            Thread.sleep(20L);
        } while (System.nanoTime() < deadline);
        assertEquals(baselineWorkers, workers());
        assertEquals(baselineSessions, sessions());
        assertTrue(descriptors() <= baselineDescriptors);
    }

    private static void exercise(String name) throws Exception {
        OpenGaussMilvusClient client = IntegrationSupport.client();
        try {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            QueryIT.load(client, name);
            client.insert(
                    InsertReq.builder()
                            .collectionName(name)
                            .data(
                                    Arrays.asList(
                                            InsertIT.row(1L, "a"), InsertIT.row(2L, "b"),
                                            InsertIT.row(3L, "c"), InsertIT.row(4L, "d")))
                            .build());
            OpenGaussQueryIterator query =
                    client.queryIterator(
                            QueryIteratorReq.builder().collectionName(name).batchSize(1).build());
            OpenGaussSearchIterator search =
                    client.searchIteratorV2(
                            SearchIteratorReqV2.builder()
                                    .collectionName(name)
                                    .batchSize(1)
                                    .limit(2)
                                    .vectors(
                                            Collections.singletonList(
                                                    new FloatVec(Arrays.asList(0F, 0F))))
                                    .build());
            assertEquals(1, query.next().size());
            assertEquals(1, search.next().size());
            assertEquals(
                    1,
                    client.getAsync(
                                    GetReq.builder()
                                            .collectionName(name)
                                            .ids(Collections.singletonList(1L))
                                            .build())
                            .get(3, TimeUnit.SECONDS)
                            .getQueryResults()
                            .size());
            client.close();
            assertThrows(OpenGaussMilvusException.class, query::next);
            assertThrows(OpenGaussMilvusException.class, search::next);
        } finally {
            client.close();
            try (OpenGaussMilvusClient cleanup = IntegrationSupport.client()) {
                cleanup.dropCollection(DropCollectionReq.builder().collectionName(name).build());
            }
        }
    }

    private static long descriptors() throws Exception {
        try (java.util.stream.Stream<java.nio.file.Path> paths =
                Files.list(Paths.get("/proc/self/fd"))) {
            return paths.count();
        }
    }

    private static long workers() {
        return Thread.getAllStackTraces().keySet().stream()
                .filter(
                        thread ->
                                thread.isAlive()
                                        && "opengauss-milvus-async".equals(thread.getName()))
                .count();
    }

    private static long sessions() throws Exception {
        try (Connection observer = IntegrationSupport.observer();
                Statement query = observer.createStatement();
                ResultSet rows =
                        query.executeQuery(
                                "SELECT count(*) FROM pg_stat_activity WHERE usename=current_user"
                                    + " AND application_name='opengauss_milvus_sdk'")) {
            rows.next();
            return rows.getLong(1);
        }
    }
}
