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

import org.junit.Test;
import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.iterator.IteratorRegistry;
import org.opengauss.milvus.iterator.RegistryTestIterator;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.sql.Connection;
import java.sql.SQLException;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Real H2 transactions expose commit and cleanup boundary failures without faking database results.
 *
 * @since 0.1.0
 */
public class TransactionFaultTest {
    @Test
    public void dataSourceClientUsesOneNewConnectionForLaterConcurrentCalls() throws Exception {
        javax.sql.DataSource base = ConnectionTest.source("client_connection_recovery");
        AtomicInteger mode = new AtomicInteger();
        AtomicInteger borrows = new AtomicInteger();
        try (Connection first = base.getConnection(); Connection replacement = base.getConnection()) {
            javax.sql.DataSource source = connectionSource(() ->
                    borrows.getAndIncrement() == 0 ? wrapped(first, mode) : replacement);
            try (OpenGaussMilvusClient client = TestConnections.client(source, 5, 1, 32)) {
                mode.set(1);
                OpenGaussMilvusException failure = assertThrows(OpenGaussMilvusException.class,
                        client::getServerVersion);
                assertEquals("unknown", failure.getCommitOutcome());
                assertFalse(failure.isRetryable());
                assertFalse(client.isClosed());
                assertEquals(1, borrows.get());

                java.util.concurrent.ExecutorService callers = TestConnections.fixedPool(2);
                try {
                    java.util.concurrent.Future<String> one = callers.submit(client::getServerVersion);
                    java.util.concurrent.Future<String> two = callers.submit(client::getServerVersion);
                    assertEquals(one.get(3, java.util.concurrent.TimeUnit.SECONDS),
                            two.get(3, java.util.concurrent.TimeUnit.SECONDS));
                } finally {
                    callers.shutdownNow();
                }
                assertTrue(first.isClosed());
                client.close();
                assertTrue(replacement.isClosed());
                assertThrows(OpenGaussMilvusException.class, client::getServerVersion);
            }
        }
    }

    @Test
    public void recoveryRejectsAConnectionToAnotherPhysicalDatabase() throws Exception {
        javax.sql.DataSource base = ConnectionTest.source("recovery_expected");
        javax.sql.DataSource other = ConnectionTest.source("recovery_wrong");
        AtomicInteger mode = new AtomicInteger();
        AtomicInteger borrows = new AtomicInteger();
        try (Connection first = base.getConnection(); Connection wrong = other.getConnection();
                Connection replacement = base.getConnection()) {
            javax.sql.DataSource source = connectionSource(() -> {
                int position = borrows.getAndIncrement();
                return position == 0 ? wrapped(first, mode) : position == 1 ? wrong : replacement;
            });
            try (OpenGaussMilvusClient client = TestConnections.client(source, 5)) {
                mode.set(1);
                assertEquals("unknown", assertThrows(OpenGaussMilvusException.class,
                        client::getServerVersion).getCommitOutcome());
                OpenGaussMilvusException mismatch = assertThrows(OpenGaussMilvusException.class,
                        client::getServerVersion);
                assertEquals("not_started", mismatch.getCommitOutcome());
                assertEquals("3F000", mismatch.getSqlState());
                assertTrue(wrong.isClosed());
                assertFalse(client.getServerVersion().isEmpty());
            }
        }
    }

    @Test
    public void lateReplacementIsReleasedWithoutRunningTheRequest() throws Exception {
        try (DelayedRecovery fixture = new DelayedRecovery("late_recovery");
                OpenGaussMilvusClient client = TestConnections.client(fixture.source(), 1)) {
            fixture.breakOriginal(client);
            java.util.concurrent.ExecutorService worker = TestConnections.singleWorker();
            try {
                java.util.concurrent.Future<OpenGaussMilvusException> result = worker.submit(() ->
                        assertThrows(OpenGaussMilvusException.class, client::getServerVersion));
                assertTrue(fixture.borrowStarted.await(2, TimeUnit.SECONDS));
                OpenGaussMilvusException failure = result.get(3, TimeUnit.SECONDS);
                assertEquals("HYT00", failure.getSqlState());
                assertEquals("not_started", failure.getCommitOutcome());
                fixture.releaseBorrow.countDown();
                assertTrue(fixture.released.await(2, TimeUnit.SECONDS));
                assertTrue(fixture.late.isClosed());
                assertFalse(client.isClosed());
            } finally {
                fixture.releaseBorrow.countDown();
                worker.shutdownNow();
            }
        }
    }

    @Test
    public void closingAfterRecoveryFinishesReleasesTheConnection() throws Exception {
        try (DelayedRecovery fixture = new DelayedRecovery("completed_recovery");
                OpenGaussMilvusClient client = TestConnections.client(fixture.source(), 5)) {
            fixture.breakOriginal(client);
            java.util.concurrent.CompletableFuture<?> pending = client.queryAsync(
                    io.milvus.v2.service.vector.request.QueryReq.builder()
                            .collectionName("items").limit(1).build());
            try {
                assertTrue(fixture.borrowStarted.await(2, TimeUnit.SECONDS));
            } finally {
                fixture.releaseBorrow.countDown();
            }
            // Standard Future cancellation cannot end JDBC recovery. Wait for the real
            // operation to finish (the requested collection does not exist), then close.
            assertThrows(java.util.concurrent.ExecutionException.class,
                    () -> pending.get(3, TimeUnit.SECONDS));
            client.close();
            assertTrue(client.isClosed());
            assertTrue(fixture.released.await(2, TimeUnit.SECONDS));
            assertTrue(fixture.late.isClosed());
        }
    }

    private static final class DelayedRecovery implements AutoCloseable {
        private final Connection first;
        private final Connection late;
        private final CountDownLatch borrowStarted = new CountDownLatch(1);
        private final CountDownLatch releaseBorrow = new CountDownLatch(1);
        private final CountDownLatch released = new CountDownLatch(1);
        private final AtomicInteger mode = new AtomicInteger();
        private final AtomicInteger borrows = new AtomicInteger();

        private DelayedRecovery(String name) throws SQLException {
            javax.sql.DataSource base = ConnectionTest.source(name);
            first = base.getConnection();
            late = base.getConnection();
        }

        private javax.sql.DataSource source() {
            return connectionSource(() -> {
                if (borrows.getAndIncrement() == 0) {
                    return wrapped(first, mode);
                }
                borrowStarted.countDown();
                boolean isFinished = false;
                while (!isFinished) {
                    try {
                        releaseBorrow.await();
                        isFinished = true;
                    } catch (InterruptedException ignored) {
                        // Model a DataSource that cannot cancel an in-progress borrow.
                    }
                }
                return Connection.class.cast(Proxy.newProxyInstance(
                        TransactionFaultTest.class.getClassLoader(), new Class<?>[] {Connection.class},
                        (proxy, method, arguments) -> {
                            try {
                                boolean isClosing = method.getName().equals("close");
                                Object result = method.invoke(late, arguments);
                                if (isClosing) {
                                    released.countDown();
                                }
                                return result;
                            } catch (InvocationTargetException failure) {
                                throw failure.getCause();
                            }
                        }));
            });
        }

        private void breakOriginal(OpenGaussMilvusClient client) {
            mode.set(1);
            assertEquals("unknown", assertThrows(OpenGaussMilvusException.class,
                    client::getServerVersion).getCommitOutcome());
        }

        @Override
        public void close() throws SQLException {
            releaseBorrow.countDown();
            first.close();
            late.close();
        }
    }

    private static javax.sql.DataSource connectionSource(
            java.util.function.Supplier<Connection> borrow) {
        return javax.sql.DataSource.class.cast(Proxy.newProxyInstance(
                TransactionFaultTest.class.getClassLoader(), new Class<?>[] {javax.sql.DataSource.class},
                (proxy, method, arguments) -> {
                    if (method.getName().equals("getConnection")) {
                        return borrow.get();
                    }
                    throw new AssertionError(method.getName());
                }));
    }

    @Test
    public void failedAutocommitRestorationInvalidatesTheSession() throws Exception {
        AtomicInteger mode = new AtomicInteger();
        try (Connection raw = ConnectionTest.source("top_level_restore_error").getConnection();
                JdbcSession session = TestConnections.session(wrapped(raw, mode), 5)) {
            mode.set(4);
            OpenGaussMilvusException failure = assertThrows(
                    OpenGaussMilvusException.class, () -> session.runTopLevel(sql -> "ANALYZE"));
            assertEquals("committed", failure.getCommitOutcome());
            assertEquals("08006", failure.getSqlState());
            assertThrows(OpenGaussMilvusException.class, session::getServerVersion);
        }
    }

    @Test
    public void failedRollbackNeverReportsTheOriginalNotStartedOutcome() throws Exception {
        AtomicInteger mode = new AtomicInteger();
        try (Connection raw = ConnectionTest.source("unchecked_rollback").getConnection();
                JdbcSession session = TestConnections.session(wrapped(raw, mode), 5)) {
            session.run(sql -> sql.update("CREATE TABLE rollback_rows(id INTEGER)"));
            mode.set(2);
            OpenGaussMilvusException failed =
                    assertThrows(
                            OpenGaussMilvusException.class,
                            () ->
                                    session.run(
                                            sql -> {
                                                sql.update("INSERT INTO rollback_rows VALUES(7)");
                                                org.opengauss.milvus.schema.Checks.require(
                                                        false, "Invalid later value");
                                                return null;
                                            }));
            assertEquals("unknown", failed.getCommitOutcome());
            assertEquals("08006", failed.getSqlState());
        }
    }

    @Test
    public void failedCursorInitializationPreservesStateAndReleasesCandidate() throws Exception {
        AtomicInteger borrows = new AtomicInteger();
        try (Connection main = ConnectionTest.source("cursor_init_main").getConnection();
                Connection candidate = ConnectionTest.source("cursor_init_candidate").getConnection();
                IteratorRegistry registry = new IteratorRegistry()) {
            Connection failing = failCursorReadOnly(candidate);
            javax.sql.DataSource source = connectionSource(
                    () -> borrows.getAndIncrement() == 0 ? main : failing);
            try (JdbcSession session = TestConnections.session(source, 5)) {
                OpenGaussMilvusException failure = assertThrows(OpenGaussMilvusException.class,
                        () -> session.route(null, () -> registry.<RegistryTestIterator>open(registration -> {
                            session.openCursor(registration);
                            throw new AssertionError("Cursor initialization should fail");
                        })));
                assertEquals("08006", failure.getSqlState());
                assertEquals("not_started", failure.getCommitOutcome());
                assertTrue(failure.getCause() instanceof SQLException);
                assertTrue(candidate.isClosed());
                assertFalse(main.isClosed());
            }
        }
    }

    private static Connection failCursorReadOnly(Connection candidate) {
        Object adapter = Proxy.newProxyInstance(TransactionFaultTest.class.getClassLoader(),
                new Class<?>[] {Connection.class}, (proxy, method, arguments) -> {
                    if (method.getName().equals("setReadOnly")) {
                        throw new SQLException("Cursor initialization transport failure", "08006");
                    }
                    try {
                        return method.invoke(candidate, arguments);
                    } catch (InvocationTargetException failure) {
                        throw failure.getCause();
                    }
                });
        assertTrue(adapter instanceof Connection);
        return (Connection) adapter;
    }

    @Test
    public void sqlFailurePreservesSanitizedSecondaryRollbackDiagnostic() throws Exception {
        AtomicInteger mode = new AtomicInteger();
        try (Connection raw = ConnectionTest.source("secondary_rollback").getConnection();
                JdbcSession session = TestConnections.session(wrapped(raw, mode), 5)) {
            session.run(sql -> sql.update("CREATE TABLE duplicate_rows(id INTEGER PRIMARY KEY)"));
            session.run(sql -> sql.update("INSERT INTO duplicate_rows VALUES(1)"));
            mode.set(2);
            OpenGaussMilvusException failed =
                    assertThrows(
                            OpenGaussMilvusException.class,
                            () ->
                                    session.run(
                                            sql ->
                                                    sql.update(
                                                            "INSERT INTO duplicate_rows"
                                                                    + " VALUES(1)")));
            assertEquals("23505", failed.getSqlState());
            assertEquals("unknown", failed.getCommitOutcome());
            assertTrue(failed.getCause() instanceof SQLException);
            assertEquals("23505", ((SQLException) failed.getCause()).getSQLState());
            assertFalse(failed.toString().contains("Synthetic rollback transport failure"));
            Throwable[] suppressed = failed.getSuppressed();
            assertEquals(1, suppressed.length);
            assertTrue(suppressed[0] instanceof OpenGaussMilvusException);
            OpenGaussMilvusException rollback = (OpenGaussMilvusException) suppressed[0];
            assertEquals("08006", rollback.getSqlState());
            assertEquals("unknown", rollback.getCommitOutcome());
            assertTrue(rollback.getCause() instanceof SQLException);
            assertEquals("08006", ((SQLException) rollback.getCause()).getSQLState());
            assertFalse(failed.getCause() == rollback.getCause());
            assertEquals("JDBC rollback could not be confirmed", rollback.getMessage());
            assertFalse(rollback.getMessage().contains("Synthetic rollback transport failure"));
            assertFalse(rollback.toString().contains("Synthetic rollback transport failure"));
            assertEquals("JDBC operation failed", rollback.getCause().getMessage());
            assertFalse(rollback.getCause().toString().contains("Synthetic rollback transport failure"));
        }
    }

    private static Connection wrapped(Connection raw, AtomicInteger mode) {
        return Connection.class.cast(
                Proxy.newProxyInstance(
                        TransactionFaultTest.class.getClassLoader(),
                        new Class<?>[] {Connection.class},
                        (proxy, method, arguments) -> {
                            if (method.getName().equals("rollback") && mode.get() == 2) {
                                throw new SQLException(
                                        "Synthetic rollback transport failure", "08006");
                            }
                            if (method.getName().equals("setAutoCommit")
                                    && Boolean.FALSE.equals(arguments[0]) && mode.get() == 4) {
                                throw new SQLException("Synthetic restore failure", "08006");
                            }

                            try {
                                Object result = method.invoke(raw, arguments);

                                if (method.getName().equals("commit")
                                        && mode.get() == 1) {
                                    throw new SQLException("Commit acknowledgement lost", "08006");
                                }

                                return result;
                            } catch (InvocationTargetException failure) {
                                throw failure.getCause();
                            }
                        }));
    }
}
