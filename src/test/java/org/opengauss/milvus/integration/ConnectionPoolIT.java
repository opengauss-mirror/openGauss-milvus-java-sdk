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

import io.milvus.response.QueryResultsWrapper;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.QueryIteratorReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.GetResp;
import io.milvus.v2.service.vector.response.QueryResp;
import io.milvus.v2.service.vector.response.SearchResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.TestConnections;
import org.opengauss.milvus.iterator.OpenGaussQueryIterator;

import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.BrokenBarrierException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Real openGauss integration tests for Ticket 09: maxConnections=1 anti-self-deadlock,
 * concurrent async reads across pooled connections, shared-client concurrent BM25 inserts,
 * concurrent search + ANALYZE pg_locks checks, and 5-step close() backend session release.
 *
 * @since 0.1.0
 */
public class ConnectionPoolIT {
    @Test
    public void maxConnectionsOneSupportsIteratorAndAnalyzeWithoutDeadlock() throws Exception {
        String name = "pool_one_no_deadlock";
        String appName = "pool_one_" + UUID.randomUUID().toString().replace("-", "").substring(0, 12);
        try (OpenGaussMilvusClient client = IntegrationSupport.client(appName, 1, 8);
                Connection observer = IntegrationSupport.observer()) {
            HybridFixtures.prepare(client, name);
            try (OpenGaussQueryIterator iter = client.queryIterator(QueryIteratorReq.builder()
                    .collectionName(name)
                    .batchSize(1)
                    .limit(-1)
                    .build())) {
                List<Long> pids = sessionPids(observer, appName);
                assertEquals("Expected 1 main + 1 independent cursor session", 2, pids.size());
                assertTrue("Cursor PID must be positive", pids.get(1) > 0L);
                QueryResp concurrentQuery = client.query(QueryReq.builder()
                        .collectionName(name)
                        .filter("custom_key >= 1")
                        .limit(10)
                        .build());
                assertFalse(concurrentQuery.getQueryResults().isEmpty());
                int totalRows = 0;
                while (true) {
                    List<QueryResultsWrapper.RowRecord> page = iter.next();
                    if (page.isEmpty()) {
                        break;
                    }
                    totalRows += page.size();
                }
                assertTrue("Expected rows from streaming iterator", totalRows >= 3);
            }
            awaitSessionCount(observer, appName, 1L);

            // 2) analyzeCollection with maxConnections=1 must complete within deadline without self-deadlock.
            client.analyzeCollection(name);
            awaitSessionCount(observer, appName, 1L);

            client.close();
            awaitSessionCount(observer, appName, 0L);
        }
    }

    @Test
    public void sharedClientRunsConcurrentAsyncReadsInParallel() throws Exception {
        SearchSqlTrace trace = new SearchSqlTrace();
        Set<Long> observedPids = Collections.newSetFromMap(new ConcurrentHashMap<>());
        int concurrency = 4;
        AtomicBoolean barrierActive = installParallelReadBarrier(trace, concurrency, observedPids);
        try (OpenGaussMilvusClient client = TestConnections.client(trace, 15, concurrency, 8)) {
            String name = "pool_async_parallel";
            HybridFixtures.prepare(client, name);
            barrierActive.set(true);
            verifyFourParallelAsyncReads(client, name);
            assertEquals("All 4 async read methods must execute in parallel on 4 distinct backend PIDs",
                    concurrency, observedPids.size());
        }
    }

    private static AtomicBoolean installParallelReadBarrier(
            SearchSqlTrace trace, int concurrency, Set<Long> observedPids) {
        Set<Connection> readConnections = Collections.newSetFromMap(new ConcurrentHashMap<>());
        CyclicBarrier parallelReads = new CyclicBarrier(concurrency);
        AtomicBoolean barrierActive = new AtomicBoolean(false);
        trace.beforePrepare((connection, sql) -> {
            if (barrierActive.get() && sql.contains("_og_milvus_java_collections")) {
                readConnections.add(connection);
            }
        });
        trace.beforeCommit(connection -> {
            if (!barrierActive.get() || !readConnections.remove(connection)) {
                return;
            }
            observedPids.add(IntegrationSupport.backendPid(connection));
            try {
                parallelReads.await(5, TimeUnit.SECONDS);
            } catch (InterruptedException | BrokenBarrierException | TimeoutException failure) {
                throw new SQLException("Concurrent async reads did not run in parallel", failure);
            }
        });
        return barrierActive;
    }

    private static void verifyFourParallelAsyncReads(OpenGaussMilvusClient client, String name)
            throws Exception {
        CompletableFuture<GetResp> getFuture = client.getAsync(
                GetReq.builder().collectionName(name).ids(Collections.singletonList(1L)).build());
        CompletableFuture<QueryResp> queryFuture = client.queryAsync(
                QueryReq.builder().collectionName(name).filter("custom_key >= 1").limit(5).build());
        CompletableFuture<SearchResp> searchFuture = client.searchAsync(SchemaDsl.singleVectorSearch(
                name, "dense_a", new FloatVec(Arrays.asList(1F, 0F)), 2));
        CompletableFuture<SearchResp> hybridFuture = client.hybridSearchAsync(
                SchemaDsl.denseTextRrfHybrid(name, "dense_a", "sparse", "database", 2));
        assertEquals(1, getFuture.get(10, TimeUnit.SECONDS).getQueryResults().size());
        assertFalse(queryFuture.get(10, TimeUnit.SECONDS).getQueryResults().isEmpty());
        assertFalse(searchFuture.get(10, TimeUnit.SECONDS).getSearchResults().get(0).isEmpty());
        assertFalse(hybridFuture.get(10, TimeUnit.SECONDS).getSearchResults().get(0).isEmpty());
    }

    @Test
    public void sharedClientSearchesHoldAccessShareAndDoNotBlockAnalyze() throws Exception {
        SearchSqlTrace trace = new SearchSqlTrace();
        SearchLockProbe probe = new SearchLockProbe();
        int searchers = 3;
        installSearchLockObserver(trace, searchers, probe);
        CountDownLatch inAnalyze = new CountDownLatch(1);
        CountDownLatch releaseAnalyze = new CountDownLatch(1);
        IntegrationSupport.installAnalyzePause(trace, inAnalyze, releaseAnalyze);
        ExecutorService workers = TestConnections.fixedPool(searchers + 1);
        try (OpenGaussMilvusClient shared = TestConnections.client(trace, 15, 8, 16)) {
            String name = "pool_search_analyze_locks";
            HybridFixtures.prepare(shared, name);
            Future<?> analyzeTask = workers.submit(() -> shared.analyzeCollection(name));
            assertTrue(inAnalyze.await(10, TimeUnit.SECONDS));
            try {
                runAndVerifyConcurrentSearches(shared, workers, name, searchers, probe);
            } finally {
                probe.observeLocks.set(false);
                releaseAnalyze.countDown();
            }
            analyzeTask.get(10, TimeUnit.SECONDS);
        } finally {
            workers.shutdownNow();
            assertTrue(workers.awaitTermination(5, TimeUnit.SECONDS));
        }
    }

    private static void installSearchLockObserver(
            SearchSqlTrace trace, int searchers, SearchLockProbe probe) {
        Set<Connection> searchConnections = Collections.newSetFromMap(new ConcurrentHashMap<>());
        trace.beforePrepare((connection, sql) -> {
            if (probe.observeLocks.get() && sql.contains("_og_milvus_java_collections")) {
                searchConnections.add(connection);
            }
        });
        CyclicBarrier allSearching = new CyclicBarrier(searchers);
        trace.beforeCommit(connection -> {
            if (!probe.observeLocks.get() || !searchConnections.remove(connection)) {
                return;
            }
            probe.observedModes.addAll(IntegrationSupport.currentRelationLockModes(connection));
            if (hasUnGrantedRelationLocks(connection)) {
                probe.anyUnGrantedWait.set(true);
            }
            try {
                allSearching.await(5, TimeUnit.SECONDS);
            } catch (InterruptedException | BrokenBarrierException | TimeoutException failure) {
                throw new SQLException("Concurrent searches did not overlap", failure);
            }
        });
    }

    private static void runAndVerifyConcurrentSearches(
            OpenGaussMilvusClient shared, ExecutorService workers, String name,
            int searchers, SearchLockProbe probe) throws Exception {
        probe.observeLocks.set(true);
        List<Future<SearchResp>> searchTasks = new ArrayList<>();
        for (int i = 0; i < searchers; i++) {
            searchTasks.add(workers.submit(() -> shared.search(SchemaDsl.singleVectorSearch(
                    name, "dense_a", new FloatVec(Arrays.asList(1F, 0F)), 2))));
        }
        for (Future<SearchResp> task : searchTasks) {
            assertFalse(task.get(10, TimeUnit.SECONDS).getSearchResults().get(0).isEmpty());
        }
        probe.observeLocks.set(false);
        assertFalse("Concurrent searches must have zero ungranted waits in pg_locks",
                probe.anyUnGrantedWait.get());
        for (String mode : probe.observedModes) {
            assertEquals("Concurrent search must only hold AccessShareLock", "AccessShareLock", mode);
        }
    }

    @Test
    public void sharedClientRunsConcurrentBm25InsertsWithoutDeadlock() throws Exception {
        try (OpenGaussMilvusClient shared = IntegrationSupport.client(16, 32)) {
            IntegrationSupport.verifyConcurrentBm25Inserts(
                    "pool_bm25_shared_concurrent", 15, shared, shared, shared);
        }
    }

    @Test
    public void closeReleasesAllSessionsAndDrainsQueuedAsyncFutures() throws Exception {
        String name = "pool_close_drain_real";
        String appName = "pool_close_" + UUID.randomUUID().toString().replace("-", "").substring(0, 12);
        ExecutorService workers = TestConnections.singleWorker();
        try (Connection blocker = IntegrationSupport.observer();
                Connection observer = IntegrationSupport.observer()) {
            OpenGaussMilvusClient client = IntegrationSupport.client(appName, 1, 2);
            try {
                HybridFixtures.prepare(client, name);
                OpenGaussQueryIterator cursor = client.queryIterator(QueryIteratorReq.builder()
                        .collectionName(name).batchSize(1).limit(-1).build());
                assertEquals(1, cursor.next().size());
                assertEquals(2L, sessionPids(observer, appName).size());
                IntegrationSupport.lockCatalogExclusive(blocker);
                CloseDrainFixture fixture = new CloseDrainFixture(
                        client, cursor, blocker, observer, workers);
                verifyCloseDrainsAsyncAndSessions(fixture, name, appName);
            } finally {
                blocker.rollback();
                client.close();
            }
        } finally {
            workers.shutdownNow();
            assertTrue(workers.awaitTermination(5, TimeUnit.SECONDS));
        }
    }

    private static void verifyCloseDrainsAsyncAndSessions(
            CloseDrainFixture fixture, String name, String appName) throws Exception {
        CompletableFuture<QueryResp> active = fixture.client.queryAsync(QueryReq.builder()
                .collectionName(name).filter("custom_key == 1").limit(1).build());
        awaitBlockedSession(fixture.observer, appName);
        assertFalse(active.isDone());
        CompletableFuture<QueryResp> queued = fixture.client.queryAsync(QueryReq.builder()
                .collectionName(name).filter("custom_key == 2").limit(1).build());
        CompletableFuture<QueryResp> queuedSecond = fixture.client.queryAsync(QueryReq.builder()
                .collectionName(name).filter("custom_key == 3").limit(1).build());
        assertThrows(ExecutionException.class, () -> fixture.client.queryAsync(QueryReq.builder()
                .collectionName(name).filter("custom_key == 4").limit(1).build())
                .get(3, TimeUnit.SECONDS));
        Future<?> closing = fixture.workers.submit(fixture.client::close);
        awaitClientClosed(fixture.client);
        assertFalse("Queued future must not complete before SQL resources are released", queued.isDone());
        assertFalse("Second queued future must not complete before SQL resources are released", queuedSecond.isDone());
        assertFalse("close() must wait for in-flight query lease before Step 4", closing.isDone());
        fixture.blocker.rollback();
        closing.get(10, TimeUnit.SECONDS);
        assertEquals(1, active.get(5, TimeUnit.SECONDS).getQueryResults().size());
        ExecutionException queuedFailure = assertThrows(ExecutionException.class,
                () -> queued.get(5, TimeUnit.SECONDS));
        assertTrue(queuedFailure.getCause() instanceof OpenGaussMilvusException);
        assertEquals("not_started", ((OpenGaussMilvusException) queuedFailure.getCause()).getCommitOutcome());
        assertThrows(ExecutionException.class, () -> queuedSecond.get(5, TimeUnit.SECONDS));
        assertThrows(OpenGaussMilvusException.class, fixture.cursor::next);
        awaitSessionCount(fixture.observer, appName, 0L);
    }

    private static void awaitClientClosed(OpenGaussMilvusClient client) throws InterruptedException {
        long stopDeadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3);
        while (!client.isClosed() && System.nanoTime() < stopDeadline) {
            Thread.sleep(10L);
        }
        assertTrue(client.isClosed());
    }

    private static boolean hasUnGrantedRelationLocks(Connection connection) throws SQLException {
        try (PreparedStatement sql = connection.prepareStatement(
                "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_locks l"
                        + " JOIN pg_catalog.pg_class c ON c.oid=l.relation"
                        + " JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace"
                        + " WHERE l.pid=pg_backend_pid() AND l.locktype='relation' AND NOT l.granted"
                        + " AND n.nspname <> 'pg_catalog' AND n.nspname <> 'information_schema')")) {
            try (ResultSet rows = sql.executeQuery()) {
                return rows.next() && rows.getBoolean(1);
            }
        }
    }

    private static List<Long> sessionPids(Connection observer, String applicationName) throws Exception {
        List<Long> pids = new ArrayList<>();
        try (PreparedStatement sql = observer.prepareStatement(
                "SELECT pid FROM pg_catalog.pg_stat_activity WHERE usename=current_user"
                        + " AND datname=current_database() AND application_name=? ORDER BY pid")) {
            sql.setString(1, applicationName);
            try (ResultSet rows = sql.executeQuery()) {
                while (rows.next()) {
                    pids.add(rows.getLong(1));
                }
            }
        }
        return pids;
    }

    private static void awaitSessionCount(Connection observer, String applicationName, long expected)
            throws Exception {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
        long actual = sessionPids(observer, applicationName).size();
        while (actual != expected && System.nanoTime() < deadline) {
            Thread.sleep(20L);
            actual = sessionPids(observer, applicationName).size();
        }
        assertEquals("Unexpected backend session count for " + applicationName, expected, actual);
    }

    private static void awaitBlockedSession(Connection observer, String applicationName) throws Exception {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
        try (PreparedStatement sql = observer.prepareStatement(
                "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_locks l"
                        + " JOIN pg_catalog.pg_stat_activity a ON a.pid=l.pid AND a.datid=l.database"
                        + " WHERE NOT l.granted AND a.usename=current_user"
                        + " AND a.datname=current_database() AND a.application_name=?)")) {
            sql.setString(1, applicationName);
            while (System.nanoTime() < deadline) {
                try (ResultSet rows = sql.executeQuery()) {
                    if (rows.next() && rows.getBoolean(1)) {
                        return;
                    }
                }
                Thread.sleep(10L);
            }
        }
        throw new AssertionError("Async session did not enter lock wait for " + applicationName);
    }

    private static final class SearchLockProbe {
        private final Set<String> observedModes = Collections.newSetFromMap(new ConcurrentHashMap<>());
        private final AtomicBoolean anyUnGrantedWait = new AtomicBoolean(false);
        private final AtomicBoolean observeLocks = new AtomicBoolean(false);
    }

    private static final class CloseDrainFixture {
        private final OpenGaussMilvusClient client;
        private final OpenGaussQueryIterator cursor;
        private final Connection blocker;
        private final Connection observer;
        private final ExecutorService workers;

        private CloseDrainFixture(
                OpenGaussMilvusClient client, OpenGaussQueryIterator cursor,
                Connection blocker, Connection observer, ExecutorService workers) {
            this.client = client;
            this.cursor = cursor;
            this.blocker = blocker;
            this.observer = observer;
            this.workers = workers;
        }
    }
}
