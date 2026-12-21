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
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import io.milvus.v2.service.database.request.CreateDatabaseReq;
import io.milvus.v2.service.database.request.DropDatabaseReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.GetResp;
import io.milvus.v2.service.vector.response.SearchResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.TestConnections;

import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Exercises official async reads, backend routing and commit failure cleanup without fake rows.
 *
 * @since 0.1.0
 */
public class AsyncIT {
    @Test
    public void allFourOfficialReadMethodsReturnCommittedOfficialDtos() throws Exception {
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            String name = "async_four";
            HybridFixtures.prepare(client, name);
            Map<String, Boolean> checks = new LinkedHashMap<>();
            HybridFixtures.verifyAsyncReads(client, name, null, 5, checks);
            checks.forEach((check, passed) -> assertTrue(check, passed));
        }
    }

    @Test
    public void realCommitBoundaryFailureIsUnknownAndDiscardsTheConnection() throws Exception {
        SearchSqlTrace trace = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(trace)) {
            String name = "async_commit_unknown";
            HybridFixtures.prepare(client, name);
            trace.beforeCommit(
                    connection -> {
                        try (Statement fault = connection.createStatement()) {
                            fault.execute("SELECT 1/0");
                        }
                    });
            ExecutionException failure = assertThrows(
                    ExecutionException.class,
                    () -> client.queryAsync(QueryReq.builder()
                            .collectionName(name).filter("custom_key == 1").limit(1).build())
                            .get(3, TimeUnit.SECONDS));
            OpenGaussMilvusException cause = OpenGaussMilvusException.class.cast(failure.getCause());
            assertEquals("22012", cause.getSqlState());
            assertEquals("unknown", cause.getCommitOutcome());
            assertFalse(client.isClosed());
            trace.beforeCommit(connection -> {});
            assertEquals(1, client.queryAsync(QueryReq.builder().collectionName(name)
                    .filter("custom_key == 1").limit(1).build()).get(3, TimeUnit.SECONDS)
                    .getQueryResults().size());
        }
    }

    @Test
    public void aQueuedDefaultRequestRetainsItsDatabaseAcrossAWaitingSwitch() throws Exception {
        SearchSqlTrace trace = new SearchSqlTrace();
        ExecutorService switching = TestConnections.singleWorker();
        try (OpenGaussMilvusClient client = TestConnections.client(trace, 30, 1, 32);
                Connection blocker = IntegrationSupport.observer()) {
            String database = "async_route";
            client.createDatabase(CreateDatabaseReq.builder().databaseName(database).build());
            try {
                verifyQueuedRoute(client, trace, blocker, switching, database);
            } finally {
                blocker.rollback();
                client.useDatabase("default");
                client.dropDatabase(DropDatabaseReq.builder().databaseName(database).build());
            }
        } finally {
            switching.shutdownNow();
            assertTrue(switching.awaitTermination(3, TimeUnit.SECONDS));
        }
    }

    @Test
    public void concurrentAsyncReadsHonorSnapshotAcrossUseDatabase() throws Exception {
        SearchSqlTrace trace = new SearchSqlTrace();
        String database = "async_pool_snap";
        String name = "async_pool_route";
        try (OpenGaussMilvusClient client = TestConnections.client(trace);
                Connection blocker = IntegrationSupport.observer()) {
            client.createDatabase(CreateDatabaseReq.builder().databaseName(database).build());
            try {
                HybridFixtures.prepare(client, name);
                IntegrationSupport.lockCatalogExclusive(blocker);
                CompletableFuture<SearchResp> searchFuture = client.searchAsync(search(name));
                CompletableFuture<GetResp> getFuture = client.getAsync(GetReq.builder()
                        .collectionName(name).ids(Collections.singletonList(1L)).build());
                // With default maxConnections=16, useDatabase completes immediately without draining pool!
                client.useDatabase(database);
                assertEquals(database, client.currentUsedDatabase());
                blocker.rollback();

                SearchResp searchResp = searchFuture.get(5, TimeUnit.SECONDS);
                assertFalse(searchResp.getSearchResults().get(0).isEmpty());
                GetResp getResp = getFuture.get(5, TimeUnit.SECONDS);
                assertEquals(1L, getResp.getQueryResults().get(0).getEntity().get("custom_key"));
            } finally {
                blocker.rollback();
                client.useDatabase("default");
                client.dropDatabase(DropDatabaseReq.builder().databaseName(database).build());
            }
        }
    }

    private static void verifyQueuedRoute(
            OpenGaussMilvusClient client, SearchSqlTrace trace, Connection blocker,
            ExecutorService switching, String database) throws Exception {
        String name = "async_original_route";
        HybridFixtures.prepare(client, name);
        Connection latest = trace.latestConnection();
        long pid = IntegrationSupport.backendPid(latest);
        latest.commit();
        IntegrationSupport.lockCatalogExclusive(blocker);
        CompletableFuture<SearchResp> active = client.searchAsync(search(name));
        awaitWaiter(blocker, pid);
        assertFalse(active.isDone());
        AtomicReference<Thread> thread = new AtomicReference<>();
        Future<?> switched = switching.submit(() -> {
            thread.set(Thread.currentThread());
            try {
                client.useDatabase(database);
            } catch (InterruptedException failed) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("Test switch interrupted", failed);
            }
        });
        IntegrationSupport.awaitClientWait(thread, "useDatabase");
        assertFalse(switched.isDone());
        CompletableFuture<GetResp> queued = client.getAsync(GetReq.builder()
                .collectionName(name).ids(Collections.singletonList(1L)).build());
        blocker.rollback();
        active.get(3, TimeUnit.SECONDS);
        switched.get(3, TimeUnit.SECONDS);
        assertEquals(database, client.currentUsedDatabase());
        assertEquals(1L, queued.get(3, TimeUnit.SECONDS)
                .getQueryResults().get(0).getEntity().get("custom_key"));
    }

    private static SearchReq search(String name) {
        return SchemaDsl.singleVectorSearch(name, "dense_a", new FloatVec(Arrays.asList(0F, 0F)), 1);
    }

    private static void awaitWaiter(Connection observer, long pid) throws Exception {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2);
        try (PreparedStatement query =
                observer.prepareStatement(
                        "SELECT count(*) FROM pg_locks WHERE pid=? AND NOT granted")) {
            query.setLong(1, pid);
            do {
                try (ResultSet rows = query.executeQuery()) {
                    rows.next();
                    if (rows.getLong(1) > 0) {
                        return;
                    }
                }
                Thread.sleep(10L);
            } while (System.nanoTime() < deadline);
        }
        throw new IllegalStateException(
                "The real async backend did not enter its expected lock wait");
    }
}
