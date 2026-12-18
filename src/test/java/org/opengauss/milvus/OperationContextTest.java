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
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import org.junit.Test;
import org.opengauss.milvus.connection.CursorLease;
import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.connection.JdbcSession.UtilityLease;
import org.opengauss.milvus.connection.OperationContext;
import org.opengauss.milvus.database.NamespaceRouter;
import org.opengauss.milvus.iterator.IteratorRegistry;
import org.opengauss.milvus.iterator.RegistryTestIterator;

import java.sql.Connection;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import javax.sql.DataSource;

/**
 * Unit tests verifying OperationContext snapshot freezing, nested lease reuse,
 * local UtilityLease ownership, and lock-free IteratorRegistry factory execution.
 *
 * @since 0.1.0
 */
public class OperationContextTest {
    private static final String SECOND_DB = "db_two";
    private static final String SECOND_SCHEMA = "_og_mj_db_0123456789abcdef0123456789abcdef";

    @Test
    public void multiTxOperationSticksToEntryDatabaseAcrossRouterSwitch() throws Exception {
        DataSource routedSource = TestConnections.namespaceAwareSource(
                ConnectionTest.source("op_ctx_multi_tx"), SECOND_DB, SECOND_SCHEMA, true);
        ExecutorService executor = TestConnections.singleWorker();
        try (JdbcSession session = TestConnections.session(routedSource, 5, 4)) {
            NamespaceRouter router = new NamespaceRouter(session);
            CountDownLatch inFlightHoldingLease = new CountDownLatch(1);
            CountDownLatch routerSwitched = new CountDownLatch(1);
            Future<?> switchFuture = submitSwitch(executor, router, inFlightHoldingLease, routerSwitched);
            TxObservations observed = new TxObservations();
            String reportedName = runThreeTransactionsAcrossSwitch(
                    session, router, inFlightHoldingLease, routerSwitched, observed);
            switchFuture.get(3, TimeUnit.SECONDS);
            String rootSchema = session.getSchema();
            assertEquals("default", reportedName);
            assertEquals(Arrays.asList("default", "default", "default"), observed.databases);
            assertEquals(Arrays.asList(rootSchema, rootSchema, rootSchema), observed.schemas);
            assertEquals(observed.deadlines.get(0), observed.deadlines.get(1));
            assertEquals(observed.deadlines.get(0), observed.deadlines.get(2));
            assertNull(session.currentOperation());
            String afterSwitchSchema = router.call(null, () -> session.run(sql -> {
                assertEquals(SECOND_DB, session.currentOperation().effectiveDatabase());
                return session.getSchema();
            }));
            assertEquals(SECOND_SCHEMA, afterSwitchSchema);
        } finally {
            executor.shutdownNow();
        }
    }

    private String runThreeTransactionsAcrossSwitch(
            JdbcSession session, NamespaceRouter router,
            CountDownLatch inFlightHoldingLease, CountDownLatch routerSwitched, TxObservations observed) {
        return router.callWithName(null, entryDatabase -> {
            OperationContext entryContext = session.currentOperation();
            assertNotNull(entryContext);
            assertTrue(entryContext.isRouted());
            assertEquals("default", entryContext.effectiveDatabase());
            assertEquals("default", entryDatabase);
            // Switch must complete without draining the in-flight tx1 pool lease.
            session.run(sql -> {
                recordObservation(session, entryContext, observed);
                inFlightHoldingLease.countDown();
                awaitLatch(routerSwitched);
                return null;
            });
            recordTx(session, entryContext, observed);
            recordTx(session, entryContext, observed);
            return entryDatabase;
        });
    }

    private static void recordTx(
            JdbcSession session, OperationContext entryContext, TxObservations observed) {
        session.run(sql -> {
            recordObservation(session, entryContext, observed);
            return null;
        });
    }

    private static void recordObservation(
            JdbcSession session, OperationContext entryContext, TxObservations observed) {
        OperationContext current = session.currentOperation();
        assertSame(entryContext, current);
        observed.databases.add(current.effectiveDatabase());
        observed.schemas.add(session.getSchema());
        observed.deadlines.add(current.deadlineNanos());
    }

    private static Future<?> submitSwitch(
            ExecutorService executor, NamespaceRouter router,
            CountDownLatch ready, CountDownLatch switched) {
        return executor.submit(() -> {
            try {
                assertTrue(ready.await(3, TimeUnit.SECONDS));
                router.use(SECOND_DB);
                assertEquals(SECOND_DB, router.current());
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                throw new AssertionError(interrupted);
            } finally {
                switched.countDown();
            }
        });
    }

    private static void awaitLatch(CountDownLatch latch) {
        try {
            assertTrue(latch.await(3, TimeUnit.SECONDS));
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw new AssertionError(interrupted);
        }
    }

    @Test
    public void localUtilityLeaseSticksToEntryDatabaseAcrossRouterSwitch() throws Exception {
        DataSource routedSource = TestConnections.namespaceAwareSource(
                ConnectionTest.source("op_ctx_analyze_local"), SECOND_DB, SECOND_SCHEMA, true);
        ExecutorService executor = TestConnections.singleWorker();
        try (JdbcSession session = TestConnections.session(routedSource, 5)) {
            NamespaceRouter router = new NamespaceRouter(session);
            CountDownLatch utilityOpened = new CountDownLatch(1);
            CountDownLatch routerSwitched = new CountDownLatch(1);
            Future<?> switchFuture = submitSwitch(executor, router, utilityOpened, routerSwitched);
            String analyzedSchema = runUtilityAcrossSwitch(session, router, utilityOpened, routerSwitched);
            switchFuture.get(3, TimeUnit.SECONDS);
            assertEquals(session.getSchema(), analyzedSchema);
            assertEquals(SECOND_DB, router.current());
        } finally {
            executor.shutdownNow();
        }
    }

    private static String runUtilityAcrossSwitch(
            JdbcSession session, NamespaceRouter router,
            CountDownLatch utilityOpened, CountDownLatch routerSwitched) {
        return router.call(null, () -> {
            try (UtilityLease maintenance = new UtilityLease()) {
                maintenance.open(session);
                utilityOpened.countDown();
                awaitLatch(routerSwitched);
                return session.run(sql -> {
                    assertEquals("default", session.currentOperation().effectiveDatabase());
                    maintenance.execute("ANALYZE", 0);
                    return session.getSchema();
                });
            }
        });
    }

    @Test
    public void nestedCallReusesMainLeaseWithoutBorrowingSecondConnection() {
        AtomicInteger borrows = new AtomicInteger();
        DataSource counting = TestConnections.interceptDataSource(
                ConnectionTest.source("op_ctx_nested_reuse"), (raw, index) -> {
                    borrows.set(index);
                    return raw;
                });
        try (JdbcSession session = TestConnections.session(counting, 5)) {
            assertEquals(1, borrows.get());
            session.configureNamespaceResolver((sql, name) -> name);
            session.run(sql -> sql.update("CREATE TABLE nested_items(id INTEGER PRIMARY KEY)"));
            String initialSchema = session.getSchema();
            assertEquals(2, runNestedCommit(session));
            assertEquals(1, borrows.get());
            assertNull(session.currentOperation());
            assertEquals(initialSchema, session.getSchema());
            verifyNestedRollback(session, borrows);
        }
    }

    private static int runNestedCommit(JdbcSession session) {
        return session.route("alpha", () -> session.run(outerSql -> {
            OperationContext outer = session.currentOperation();
            assertNotNull(outer);
            assertTrue(outer.isRouted());
            assertEquals("alpha", outer.effectiveDatabase());
            assertTrue(outer.hasMainLease());
            assertFalse(outer.isNested());
            assertEquals("alpha", session.getSchema());
            outerSql.update("INSERT INTO nested_items VALUES (1)");
            int innerCount = session.run(innerSql -> {
                OperationContext inner = session.currentOperation();
                assertSame(outer, inner);
                assertTrue(inner.isNested());
                assertTrue(inner.hasMainLease());
                assertEquals("alpha", session.getSchema());
                innerSql.update("INSERT INTO nested_items VALUES (2)");
                return innerSql.query("SELECT count(*) FROM nested_items", rows -> {
                    rows.next();
                    return rows.getInt(1);
                });
            });
            assertFalse(outer.isNested());
            assertTrue(outer.hasMainLease());
            assertEquals(2, innerCount);
            return innerCount;
        }));
    }

    private static void verifyNestedRollback(JdbcSession session, AtomicInteger borrows) {
        assertThrows(IllegalStateException.class, () -> session.route("alpha", () -> session.run(outerSql -> {
            outerSql.update("INSERT INTO nested_items VALUES (3)");
            session.run(innerSql -> {
                assertTrue(session.currentOperation().isNested());
                innerSql.update("INSERT INTO nested_items VALUES (4)");
                return null;
            });
            throw new IllegalStateException("abort outer transaction");
        })));
        assertEquals(1, borrows.get());
        int persisted = session.run(sql -> sql.query("SELECT count(*) FROM nested_items", rows -> {
            rows.next();
            return rows.getInt(1);
        }));
        assertEquals(2, persisted);
    }

    @Test
    public void iteratorRegistryDoesNotHoldMonitorDuringFactoryOrConcurrentClose() throws Exception {
        ExecutorService executor = TestConnections.fixedPool(2);
        try (IteratorRegistry registry = new IteratorRegistry()) {
            CountDownLatch enteredFactory = new CountDownLatch(1);
            CountDownLatch releaseFactory = new CountDownLatch(1);
            AtomicBoolean heldLockInFactory = new AtomicBoolean(true);

            Future<RegistryTestIterator> slowOpen = executor.submit(() -> registry.open(registration -> {
                heldLockInFactory.set(Thread.holdsLock(registry));
                enteredFactory.countDown();
                try {
                    assertTrue(releaseFactory.await(3, TimeUnit.SECONDS));
                } catch (InterruptedException interrupted) {
                    Thread.currentThread().interrupt();
                    throw new AssertionError(interrupted);
                }
                return new RegistryTestIterator(null, registration);
            }));

            assertTrue(enteredFactory.await(3, TimeUnit.SECONDS));
            assertFalse(slowOpen.isDone());
            assertFalse("IteratorRegistry monitor must not be held during factory execution", heldLockInFactory.get());

            // Another thread can open and close an iterator concurrently while slowOpen is in its factory.
            Future<?> concurrentOpenAndClose = executor.submit(() -> {
                RegistryTestIterator fast = registry.open(
                        registration -> new RegistryTestIterator(null, registration));
                fast.close();
            });
            concurrentOpenAndClose.get(2, TimeUnit.SECONDS);

            releaseFactory.countDown();
            RegistryTestIterator slow = slowOpen.get(3, TimeUnit.SECONDS);
            slow.close();
        } finally {
            executor.shutdownNow();
        }
    }

    @Test
    public void iteratorRegistryClosesCursorRetainedAfterConcurrentRegistryClose() throws Exception {
        ExecutorService executor = TestConnections.singleWorker();
        try (Connection raw = ConnectionTest.source("iter_reg_concurrent_close").getConnection()) {
            IteratorRegistry registry = new IteratorRegistry();
            CountDownLatch enteredFactory = new CountDownLatch(1);
            CountDownLatch closedRegistry = new CountDownLatch(1);
            AtomicReference<CursorLease> retainedLease = new AtomicReference<>();

            Future<OpenGaussMilvusException> openFailure = executor.submit(() -> assertThrows(
                    OpenGaussMilvusException.class,
                    () -> registry.<RegistryTestIterator>open(registration -> {
                        assertFalse(Thread.holdsLock(registry));
                        enteredFactory.countDown();
                        try {
                            assertTrue(closedRegistry.await(3, TimeUnit.SECONDS));
                        } catch (InterruptedException interrupted) {
                            Thread.currentThread().interrupt();
                            throw new AssertionError(interrupted);
                        }
                        CursorLease lease = TestConnections.uninitializedCursor(raw, 5);
                        retainedLease.set(lease);
                        registration.retain(lease);
                        throw new AssertionError("retain must reject after concurrent registry close");
                    })));

            assertTrue(enteredFactory.await(3, TimeUnit.SECONDS));
            assertFalse(openFailure.isDone());
            registry.close();
            closedRegistry.countDown();

            OpenGaussMilvusException rejected = openFailure.get(3, TimeUnit.SECONDS);
            assertEquals("not_started", rejected.getCommitOutcome());
            assertNotNull(retainedLease.get());
            assertTrue("Cursor retained after concurrent close must be closed immediately", raw.isClosed());
        } finally {
            executor.shutdownNow();
        }
    }

    private static final class TxObservations {
        private final List<String> databases = new ArrayList<>();
        private final List<String> schemas = new ArrayList<>();
        private final List<Long> deadlines = new ArrayList<>();
    }
}
