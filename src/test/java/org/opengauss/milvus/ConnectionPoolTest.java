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

package org.opengauss.milvus;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import io.milvus.v2.service.vector.request.QueryReq;

import org.junit.Test;
import org.opengauss.milvus.connection.CursorLease;
import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.connection.JdbcSession.UtilityLease;
import org.opengauss.milvus.iterator.IteratorRegistry;
import org.opengauss.milvus.iterator.RegistryTestIterator;

import java.sql.Connection;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Set;
import java.util.concurrent.BrokenBarrierException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.concurrent.ScheduledThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import javax.sql.DataSource;

/**
 * Unit tests for Ticket 09: multi-connection pool (1..16), independent secondary connections,
 * concurrent opener scaling, concurrent async reads, and 5-step close().
 *
 * @since 0.1.0
 */
public class ConnectionPoolTest {
    @Test
    public void configDefaultsAndPositiveValidationForPoolAndAsyncQueue() {
        JdbcConnectionConfig defaults = JdbcConnectionConfig.builder()
                .url("jdbc:opengauss://localhost:15432/demo")
                .build();
        assertEquals(16, defaults.getMaxConnections());
        assertEquals(32, defaults.getAsyncQueueCapacity());
        assertTrue(defaults.toString().contains("maxConnections=16"));
        assertTrue(defaults.toString().contains("asyncQueueCapacity=32"));

        JdbcConnectionConfig custom = JdbcConnectionConfig.builder()
                .url("jdbc:opengauss://localhost:15432/demo")
                .maxConnections(1)
                .asyncQueueCapacity(4)
                .build();
        assertEquals(1, custom.getMaxConnections());
        assertEquals(4, custom.getAsyncQueueCapacity());

        for (int bad : new int[] {0, -1, -16}) {
            assertThrows(IllegalArgumentException.class, () -> JdbcConnectionConfig.builder()
                    .url("jdbc:opengauss://localhost:15432/demo")
                    .maxConnections(bad)
                    .build());
            assertThrows(IllegalArgumentException.class, () -> JdbcConnectionConfig.builder()
                    .url("jdbc:opengauss://localhost:15432/demo")
                    .asyncQueueCapacity(bad)
                    .build());
        }
    }

    @Test
    public void mainPoolExpandsOnDemandUpToLimitAndBoundsOverflowWaitByBudget() throws Exception {
        DataSource base = ConnectionTest.source("pool_expand_limit");
        AtomicInteger opened = new AtomicInteger();
        Set<Connection> liveConnections = Collections.newSetFromMap(new ConcurrentHashMap<>());
        DataSource tracking = TestConnections.interceptDataSource(base, (conn, index) -> {
            opened.incrementAndGet();
            liveConnections.add(conn);
            return conn;
        });
        int maxConnections = 4;
        ExecutorService workers = TestConnections.fixedPool(maxConnections + 2);
        try (JdbcSession session = TestConnections.session(tracking, 5, maxConnections)) {
            verifyPoolExpansion(session, workers, maxConnections, opened);
        } finally {
            workers.shutdownNow();
        }
        for (Connection conn : liveConnections) {
            assertTrue("All pooled connections must close on session.close()", conn.isClosed());
        }
        verifySaturatedPoolTimeout(base);
    }

    private static void verifyPoolExpansion(
            JdbcSession session, ExecutorService workers, int maxConnections, AtomicInteger opened)
            throws Exception {
        assertEquals("Pool starts lazily with 1 connection", 1, opened.get());
        CyclicBarrier allFourActive = new CyclicBarrier(maxConnections);
        CountDownLatch releaseHolders = new CountDownLatch(1);
        CountDownLatch holdersEntered = new CountDownLatch(maxConnections);
        List<Future<Integer>> holders = new ArrayList<>();
        for (int i = 0; i < maxConnections; i++) {
            int id = i;
            holders.add(workers.submit(() -> session.run(sql -> {
                holdersEntered.countDown();
                try {
                    allFourActive.await(3, TimeUnit.SECONDS);
                    assertTrue(releaseHolders.await(4, TimeUnit.SECONDS));
                } catch (InterruptedException | BrokenBarrierException | TimeoutException failure) {
                    throw new IllegalStateException(failure);
                }
                return id;
            })));
        }
        assertTrue(holdersEntered.await(3, TimeUnit.SECONDS));
        assertEquals("Pool must expand on demand to maxConnections", maxConnections, opened.get());
        Future<Integer> fifth = workers.submit(() -> session.run(sql -> 99));
        Thread.sleep(100L);
        assertFalse("5th caller must wait while all 4 pool slots are active", fifth.isDone());
        assertEquals("Pool must never exceed maxConnections", maxConnections, opened.get());
        releaseHolders.countDown();
        for (int i = 0; i < maxConnections; i++) {
            assertEquals(Integer.valueOf(i), holders.get(i).get(3, TimeUnit.SECONDS));
        }
        assertEquals(Integer.valueOf(99), fifth.get(3, TimeUnit.SECONDS));
        assertEquals(Integer.valueOf(42), session.run(sql -> 42));
        assertEquals(maxConnections, opened.get());
    }

    private static void verifySaturatedPoolTimeout(DataSource base) throws Exception {
        ExecutorService timeoutWorkers = TestConnections.singleWorker();
        CountDownLatch oneHolding = new CountDownLatch(1);
        CountDownLatch releaseOne = new CountDownLatch(1);
        try (JdbcSession shortSession = TestConnections.session(base, 1, 1)) {
            Future<?> holder = submitHoldingLease(timeoutWorkers, shortSession, oneHolding, releaseOne, 4);
            assertTrue(oneHolding.await(3, TimeUnit.SECONDS));
            assertFalse(holder.isDone());
            long started = System.nanoTime();
            OpenGaussMilvusException timeout = assertThrows(
                    OpenGaussMilvusException.class, () -> shortSession.run(sql -> 1));
            long elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - started);
            assertEquals("HYT00", timeout.getSqlState());
            assertEquals("not_started", timeout.getCommitOutcome());
            assertTrue("Pool wait timeout should expire near 1s budget, elapsedMs=" + elapsedMs,
                    elapsedMs >= 800L && elapsedMs < 3000L);
            releaseOne.countDown();
            assertThrows(ExecutionException.class, () -> holder.get(3, TimeUnit.SECONDS));
        } finally {
            releaseOne.countDown();
            timeoutWorkers.shutdownNow();
        }
    }

    @Test
    public void singleRequestBudgetCoversPoolWaitAndConnectAndSql() throws Exception {
        DataSource base = ConnectionTest.source("pool_shared_budget");
        CountDownLatch firstHolding = new CountDownLatch(1);
        CountDownLatch releaseFirst = new CountDownLatch(1);
        ExecutorService workers = TestConnections.singleWorker();
        try (JdbcSession session = TestConnections.session(base, 1, 1)) {
            Future<?> blocker = submitHoldingLease(workers, session, firstHolding, releaseFirst, 4);
            assertTrue(firstHolding.await(3, TimeUnit.SECONDS));
            assertFalse(blocker.isDone());
            ScheduledThreadPoolExecutor scheduler = new ScheduledThreadPoolExecutor(1);
            try {
                scheduler.schedule(releaseFirst::countDown, 700L, TimeUnit.MILLISECONDS);
                long start = System.nanoTime();
                OpenGaussMilvusException expired = assertThrows(OpenGaussMilvusException.class,
                        () -> runSlowCheckBudget(session));
                assertSharedBudgetExpired(start, expired);
            } finally {
                scheduler.shutdownNow();
            }
            blocker.get(3, TimeUnit.SECONDS);
        } finally {
            workers.shutdownNow();
        }
    }

    private static Boolean runSlowCheckBudget(JdbcSession session) {
        return session.run(sql -> {
            try {
                Thread.sleep(450L);
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
            }
            sql.checkBudget();
            return Boolean.TRUE;
        });
    }

    private static void assertSharedBudgetExpired(long start, OpenGaussMilvusException expired) {
        long elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - start);
        assertEquals("HYT00", expired.getSqlState());
        assertEquals("rolled_back", expired.getCommitOutcome());
        assertTrue("Shared budget must expire promptly after pool wait + work, elapsedMs=" + elapsedMs,
                elapsedMs < 2200L);
    }

    @Test
    public void concurrentOpenerScalesWithPoolAndClosesLateArrivalWithoutInit() throws Exception {
        CountDownLatch slowStarted = new CountDownLatch(1);
        CountDownLatch releaseSlow = new CountDownLatch(1);
        CountDownLatch lateClosed = new CountDownLatch(1);
        AtomicBoolean lateInitialized = new AtomicBoolean();
        DataSource source = slowSecondConnectionSource(
                ConnectionTest.source("pool_opener_scale"),
                slowStarted, releaseSlow, lateClosed, lateInitialized);
        ExecutorService workers = TestConnections.fixedPool(3);
        try (JdbcSession session = TestConnections.session(source, 1, 4)) {
            CountDownLatch holdFirst = new CountDownLatch(1);
            CountDownLatch releaseFirst = new CountDownLatch(1);
            Future<?> first = submitHoldingLease(workers, session, holdFirst, releaseFirst, 4);
            assertTrue(holdFirst.await(3, TimeUnit.SECONDS));
            assertFalse(first.isDone());
            Future<OpenGaussMilvusException> second = workers.submit(() ->
                    assertThrows(OpenGaussMilvusException.class, () -> session.run(sql -> 2)));
            assertTrue(slowStarted.await(3, TimeUnit.SECONDS));
            Future<Integer> third = workers.submit(() -> session.run(sql -> 3));
            assertEquals(Integer.valueOf(3), third.get(3, TimeUnit.SECONDS));
            OpenGaussMilvusException timedOut = second.get(3, TimeUnit.SECONDS);
            assertEquals("HYT00", timedOut.getSqlState());
            assertEquals("not_started", timedOut.getCommitOutcome());
            releaseSlow.countDown();
            assertTrue("Late-arriving connection must be closed immediately",
                    lateClosed.await(3, TimeUnit.SECONDS));
            assertFalse("Late-arriving connection must not be initialized", lateInitialized.get());
            releaseFirst.countDown();
            assertThrows(ExecutionException.class, () -> first.get(3, TimeUnit.SECONDS));
        } finally {
            releaseSlow.countDown();
            workers.shutdownNow();
        }
    }

    private static DataSource slowSecondConnectionSource(
            DataSource base, CountDownLatch slowStarted, CountDownLatch releaseSlow,
            CountDownLatch lateClosed, AtomicBoolean lateInitialized) {
        return TestConnections.interceptDataSource(base, (raw, index) -> {
            if (index != 2) {
                return raw;
            }
            slowStarted.countDown();
            awaitSlowRelease(releaseSlow);
            return TestConnections.interceptConnection(raw, (conn, method, args) -> {
                if ("setAutoCommit".equals(method.getName()) || "prepareStatement".equals(method.getName())) {
                    lateInitialized.set(true);
                }
                if ("close".equals(method.getName())) {
                    conn.close();
                    lateClosed.countDown();
                    return null;
                }
                return TestConnections.DELEGATE;
            });
        });
    }

    private static void awaitSlowRelease(CountDownLatch releaseSlow) {
        while (true) {
            try {
                assertTrue(releaseSlow.await(5, TimeUnit.SECONDS));
                return;
            } catch (InterruptedException ignored) {
                // Model a slow driver handshake.
            }
        }
    }

    private static Future<?> submitHoldingLease(
            ExecutorService workers, JdbcSession session,
            CountDownLatch entered, CountDownLatch release, long waitSeconds) {
        return workers.submit(() -> session.run(sql -> {
            entered.countDown();
            try {
                release.await(waitSeconds, TimeUnit.SECONDS);
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
            }
            return null;
        }));
    }

    @Test
    public void failedConnectionIsDestroyedWithoutReplay() throws Exception {
        DataSource base = ConnectionTest.source("pool_discard_failed");
        AtomicInteger borrows = new AtomicInteger();
        AtomicBoolean failFirstCommit = new AtomicBoolean(false);
        List<Connection> rawConnections = Collections.synchronizedList(new ArrayList<>());
        DataSource source = TestConnections.interceptDataSource(base, (raw, index) -> {
            borrows.set(index);
            rawConnections.add(raw);
            if (index != 1) {
                return raw;
            }
            return TestConnections.interceptConnection(raw, (conn, method, args) -> {
                if ("commit".equals(method.getName()) && failFirstCommit.get()) {
                    throw new SQLException("broken commit link", "08006");
                }
                return TestConnections.DELEGATE;
            });
        });

        try (JdbcSession session = TestConnections.session(source, 5, 4)) {
            AtomicInteger attempts = new AtomicInteger();
            failFirstCommit.set(true);
            OpenGaussMilvusException failed = assertThrows(OpenGaussMilvusException.class, () ->
                    session.run(sql -> attempts.incrementAndGet()));
            assertEquals("unknown", failed.getCommitOutcome());
            assertEquals("08006", failed.getSqlState());
            assertEquals("Failed transaction must never be auto-replayed", 1, attempts.get());
            assertTrue("Failed connection must be destroyed immediately", rawConnections.get(0).isClosed());
            assertEquals("No replacement connection opened before next call", 1, borrows.get());

            // Next call opens a fresh healthy connection and succeeds cleanly.
            assertEquals(Integer.valueOf(2), session.run(sql -> attempts.incrementAndGet()));
            assertEquals(2, borrows.get());
            assertFalse(rawConnections.get(1).isClosed());
        }
    }

    @Test
    public void maxConnectionsOneAvoidsSelfDeadlockOnSecondaryLeases() {
        DataSource base = ConnectionTest.source("pool_single_no_deadlock");
        AtomicInteger opened = new AtomicInteger();
        DataSource counting = TestConnections.interceptDataSource(base, (raw, index) -> {
            opened.set(index);
            return raw;
        });
        try (JdbcSession session = TestConnections.session(counting, 3, 1);
                IteratorRegistry registry = new IteratorRegistry()) {
            assertEquals(1, opened.get());
            session.route("default", () -> {
                try (UtilityLease utility = new UtilityLease()) {
                    utility.open(session);
                    assertEquals(2, opened.get());
                    session.run(sql -> {
                        utility.execute("ANALYZE", 0);
                        return null;
                    });
                }
                return null;
            });
            verifySecondaryCursorNoDeadlock(base, registry);
        }
    }

    private void verifySecondaryCursorNoDeadlock(DataSource base, IteratorRegistry registry) {
        AtomicBoolean cursorInitReachedWhileMainHeld = new AtomicBoolean(false);
        AtomicInteger cursorBorrows = new AtomicInteger();
        DataSource cursorProbe = TestConnections.interceptDataSource(base, (raw, index) -> {
            cursorBorrows.set(index);
            if (index == 1) {
                return raw;
            }
            return TestConnections.interceptConnection(raw, (conn, method, args) -> {
                if ("setReadOnly".equals(method.getName()) && !args.isEmpty()
                        && Boolean.TRUE.equals(args.get(0))) {
                    cursorInitReachedWhileMainHeld.set(true);
                }
                return TestConnections.DELEGATE;
            });
        });
        try (JdbcSession cursorSession = TestConnections.session(cursorProbe, 2, 1)) {
            assertEquals(1, cursorBorrows.get());
            OpenGaussMilvusException nonOg = assertThrows(OpenGaussMilvusException.class, () ->
                    cursorSession.route("default", () ->
                            registry.<RegistryTestIterator>open(registration -> cursorSession.run(sql -> {
                                CursorLease lease = cursorSession.openCursor(registration);
                                return new RegistryTestIterator(lease, registration);
                            }))));
            assertEquals("not_started", nonOg.getCommitOutcome());
            assertEquals("Secondary cursor must open an independent 2nd connection while main slot is held",
                    2, cursorBorrows.get());
            assertTrue("Cursor initialization must execute while maxConnections=1 main lease is held",
                    cursorInitReachedWhileMainHeld.get());
            assertEquals(Integer.valueOf(7), cursorSession.run(sql -> 7));
        }
    }

    @Test
    public void closeFollowsExactFiveStepDrainOrderingGracefully() throws Exception {
        CountDownLatch inFlightStarted = new CountDownLatch(1);
        CountDownLatch releaseInFlight = new CountDownLatch(1);
        List<Connection> allConnections = Collections.synchronizedList(new ArrayList<>());
        AtomicBoolean blockQueries = new AtomicBoolean(false);
        DataSource source = blockingQuerySource(
                ConnectionTest.source("pool_close_5step_graceful"),
                inFlightStarted, releaseInFlight, allConnections, blockQueries);
        ExecutorService workers = TestConnections.singleWorker();
        OpenGaussMilvusClient client = TestConnections.client(source, 5, 1, 4);
        try {
            blockQueries.set(true);
            CompletableFuture<?> inFlight = client.queryAsync(
                    QueryReq.builder().collectionName("items").limit(1).build());
            assertTrue(inFlightStarted.await(3, TimeUnit.SECONDS));
            verifyGracefulFiveStepClose(
                    client, workers, inFlight, releaseInFlight, allConnections);
        } finally {
            releaseInFlight.countDown();
            client.close();
            workers.shutdownNow();
        }
    }

    private static DataSource blockingQuerySource(
            DataSource base, CountDownLatch inFlightStarted, CountDownLatch releaseInFlight,
            List<Connection> allConnections, AtomicBoolean blockQueries) {
        return TestConnections.interceptDataSource(base, (raw, index) -> {
            allConnections.add(raw);
            return TestConnections.interceptConnection(raw, (conn, method, args) -> {
                if ("prepareStatement".equals(method.getName()) && blockQueries.get()
                        && !args.isEmpty() && String.valueOf(args.get(0)).contains("pg_class")) {
                    inFlightStarted.countDown();
                    try {
                        releaseInFlight.await(5, TimeUnit.SECONDS);
                    } catch (InterruptedException interrupted) {
                        Thread.currentThread().interrupt();
                    }
                }
                return TestConnections.DELEGATE;
            });
        });
    }

    private static void verifyGracefulFiveStepClose(
            OpenGaussMilvusClient client, ExecutorService workers, CompletableFuture<?> inFlight,
            CountDownLatch releaseInFlight, List<Connection> allConnections) throws Exception {
        CompletableFuture<?> queued = client.queryAsync(
                QueryReq.builder().collectionName("queued_never_runs").limit(1).build());
        AtomicBoolean allClosedWhenCallbackRan = new AtomicBoolean(false);
        AtomicReference<Throwable> callbackFailure = new AtomicReference<>();
        CountDownLatch callbackRan = new CountDownLatch(1);
        queued.whenComplete((result, error) -> {
            callbackFailure.set(error);
            allClosedWhenCallbackRan.set(areAllClosed(allConnections));
            callbackRan.countDown();
        });
        Future<?> closing = workers.submit(client::close);
        long waitDeadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2);
        while (!client.isClosed() && System.nanoTime() < waitDeadline) {
            Thread.sleep(10L);
        }
        assertTrue("Step 1 must stop admission immediately", client.isClosed());
        assertThrows(OpenGaussMilvusException.class, client::listCollections);
        assertThrows(ExecutionException.class, () -> client.queryAsync(
                QueryReq.builder().collectionName("rejected").limit(1).build()).get(2, TimeUnit.SECONDS));
        assertFalse("Queued future must not complete before Step 4 releases SQL connections", queued.isDone());
        assertFalse("close() Step 3 must wait for in-flight lease", closing.isDone());
        releaseInFlight.countDown();
        closing.get(5, TimeUnit.SECONDS);
        assertTrue(callbackRan.await(3, TimeUnit.SECONDS));
        assertTrue("All SQL connections must ALREADY be closed before Step 5 completes queued futures",
                allClosedWhenCallbackRan.get());
        assertTrue(callbackFailure.get() instanceof OpenGaussMilvusException);
        assertEquals("not_started", ((OpenGaussMilvusException) callbackFailure.get()).getCommitOutcome());
        assertThrows(ExecutionException.class, () -> inFlight.get(3, TimeUnit.SECONDS));
    }

    private static boolean areAllClosed(List<Connection> connections) {
        boolean isClosed = !connections.isEmpty();
        for (Connection conn : connections) {
            try {
                isClosed &= conn.isClosed();
            } catch (SQLException ignored) {
                isClosed = false;
            }
        }
        return isClosed;
    }

    @Test
    public void closeWaitsForPhysicalReleaseAndReportsItsFailure() throws Exception {
        CountDownLatch entered = new CountDownLatch(1);
        CountDownLatch finish = new CountDownLatch(1);
        CountDownLatch releasing = new CountDownLatch(1);
        CountDownLatch unblock = new CountDownLatch(1);
        DataSource source = TestConnections.interceptDataSource(ConnectionTest.source("pool_release_failure"),
                (raw, index) -> TestConnections.interceptConnection(raw, (conn, method, args) -> {
                    if ("close".equals(method.getName())) {
                        releasing.countDown();
                        awaitSlowRelease(unblock);
                        conn.close();
                        throw new SQLException("Release failed", "08006");
                    }
                    return TestConnections.DELEGATE;
                }));
        ExecutorService workers = TestConnections.fixedPool(2);
        try (JdbcSession session = TestConnections.session(source, 5, 1)) {
            Future<?> holder = submitHoldingLease(workers, session, entered, finish, 4);
            assertTrue(entered.await(3, TimeUnit.SECONDS));
            session.stopAdmission();
            finish.countDown();
            assertTrue(releasing.await(3, TimeUnit.SECONDS));
            Future<OpenGaussMilvusException> closing = workers.submit(() ->
                    assertThrows(OpenGaussMilvusException.class, session::close));
            assertThrows(TimeoutException.class, () -> closing.get(200, TimeUnit.MILLISECONDS));
            unblock.countDown();
            assertEquals("08006", closing.get(3, TimeUnit.SECONDS).getSqlState());
            assertThrows(ExecutionException.class, () -> holder.get(3, TimeUnit.SECONDS));
        } finally {
            finish.countDown();
            unblock.countDown();
            workers.shutdownNow();
        }
    }

    @Test
    public void closeStepThreeForceAbortsStuckInFlightLeaseAfterTimeout() throws Exception {
        DataSource base = ConnectionTest.source("pool_close_5step_abort");
        List<Connection> created = Collections.synchronizedList(new ArrayList<>());
        DataSource tracking = TestConnections.interceptDataSource(base, (conn, index) -> {
            created.add(conn);
            return conn;
        });
        ExecutorService workers = TestConnections.singleWorker();
        CountDownLatch inFlightEntered = new CountDownLatch(1);
        CountDownLatch releaseStuckThread = new CountDownLatch(1);
        try (JdbcSession session = TestConnections.session(tracking, 1, 2)) {
            Future<?> stuck = submitHoldingLease(workers, session, inFlightEntered, releaseStuckThread, 10);
            assertTrue(inFlightEntered.await(3, TimeUnit.SECONDS));
            long start = System.nanoTime();
            session.close();
            long elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - start);
            assertTrue("Step 3 must bound wait and force-abort promptly, elapsedMs=" + elapsedMs,
                    elapsedMs >= 800L && elapsedMs < 3500L);
            assertTrue("Stuck in-flight physical connection must be force-aborted/closed by Step 3",
                    created.get(0).isClosed());
            releaseStuckThread.countDown();
            assertThrows(ExecutionException.class, () -> stuck.get(3, TimeUnit.SECONDS));
        } finally {
            releaseStuckThread.countDown();
            workers.shutdownNow();
        }
    }
}
