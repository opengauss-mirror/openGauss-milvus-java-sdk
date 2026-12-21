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
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import com.google.gson.JsonObject;

import io.milvus.response.QueryResultsWrapper;
import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.database.request.CreateDatabaseReq;
import io.milvus.v2.service.database.request.DropDatabaseReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryIteratorReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.connection.CursorLease;
import org.opengauss.milvus.iterator.OpenGaussQueryIterator;
import org.opengauss.milvus.schema.SchemaTest;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.sql.Connection;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;

import javax.sql.DataSource;

/**
 * Inspects real SQL portals, bounded pages, independent namespaces and deterministic lease cleanup.
 *
 * @since 0.1.0
 */
public class QueryIteratorIT {
    @Test
    public void unlimitedIteratorReturnsLateSecondaryBorrowWithoutInitializingIt() throws Exception {
        String name = "iterator_late_borrow";
        verifyLateSecondaryBorrow(name, client -> client.queryIterator(request(name).limit(-1).build()));
    }

    @Test
    public void analyzeReturnsLateSecondaryBorrowWithoutInitializingIt() throws Exception {
        String name = "analyze_late_borrow";
        verifyLateSecondaryBorrow(name, client -> client.analyzeCollection(name));
    }

    private static void verifyLateSecondaryBorrow(String collection, Consumer<OpenGaussMilvusClient> operation)
            throws Exception {
        CountDownLatch borrowing = new CountDownLatch(1);
        CountDownLatch returnConnection = new CountDownLatch(1);
        try (OpenGaussMilvusClient setup = IntegrationSupport.client()) {
            prepare(setup, collection, 1, "late");
        }
        SearchSqlTrace primary = new SearchSqlTrace(IntegrationSupport.observer());
        Connection preparedPrimary = primary.getConnection();
        CountDownLatch returned = new CountDownLatch(1);
        AtomicInteger borrows = new AtomicInteger();
        AtomicInteger closes = new AtomicInteger();
        DataSource source = lateSource(preparedPrimary, borrowing, returnConnection, () -> {
            closes.incrementAndGet();
            returned.countDown();
        }, borrows);
        ExecutorService caller = new java.util.concurrent.ThreadPoolExecutor(1, 1, 0L, TimeUnit.MILLISECONDS,
                new java.util.concurrent.LinkedBlockingQueue<>());
        OpenGaussMilvusClient client;
        try {
            client = TestConnections.client(source, 1, 1, 32);
        } catch (OpenGaussMilvusException failure) {
            preparedPrimary.close();
            caller.shutdownNow();
            throw failure;
        }
        try {
            Future<OpenGaussMilvusException> first = caller.submit(() -> assertThrows(
                    OpenGaussMilvusException.class, () -> operation.accept(client)));
            assertTrue(borrowing.await(4, TimeUnit.SECONDS));
            assertEquals("HYT00", first.get(4, TimeUnit.SECONDS).getSqlState());
            Future<OpenGaussMilvusException> next = caller.submit(() -> assertThrows(
                    OpenGaussMilvusException.class, () -> operation.accept(client)));
            assertEquals("08001", next.get(3, TimeUnit.SECONDS).getSqlState());
            assertEquals(2, borrows.get());
            Future<?> closing = caller.submit(client::close);
            closing.get(3, TimeUnit.SECONDS);
            assertTrue(primary.latestConnection().isClosed());
        } finally {
            returnConnection.countDown();
            caller.shutdownNow();
        }
        verifyReturnedConnection(client, returned, closes);
    }

    private static void verifyReturnedConnection(OpenGaussMilvusClient client,
            CountDownLatch returned, AtomicInteger closes) throws Exception {
        assertTrue(returned.await(3, TimeUnit.SECONDS));
        client.close();
        assertTrue(closes.get() > 0);
    }

    private static DataSource lateSource(Connection preparedPrimary, CountDownLatch borrowing,
            CountDownLatch returnConnection, Runnable onClose, AtomicInteger borrows) {
        return DataSource.class.cast(Proxy.newProxyInstance(DataSource.class.getClassLoader(),
                new Class<?>[] {DataSource.class}, (proxy, method, arguments) -> {
                    assertEquals("getConnection", method.getName());
                    if (borrows.incrementAndGet() == 1) {
                        return preparedPrimary;
                    }
                    borrowing.countDown();
                    awaitLateBorrow(returnConnection);
                    Connection raw = IntegrationSupport.observer();
                    return Connection.class.cast(Proxy.newProxyInstance(Connection.class.getClassLoader(),
                            new Class<?>[] {Connection.class}, (proxyConnection, operation, values) -> {
                                assertFalse(operation.getName().equals("setAutoCommit")
                                        || operation.getName().equals("setReadOnly")
                                        || operation.getName().equals("prepareStatement"));
                                try {
                                    Object result = operation.invoke(raw, values);
                                    if (operation.getName().equals("close")) {
                                        assertTrue(raw.isClosed());
                                        onClose.run();
                                    }
                                    return result;
                                } catch (InvocationTargetException failure) {
                                    throw failure.getCause();
                                }
                            }));
                }));
    }

    private static void awaitLateBorrow(CountDownLatch returnConnection) {
        while (true) {
            try {
                assertTrue(returnConnection.await(12, TimeUnit.SECONDS));
                return;
            } catch (InterruptedException ignored) {
                // Some connection pools continue to wait after their caller is interrupted.
            }
        }
    }

    @Test
    public void unlimitedIteratorUsesANonHoldablePortalAndReleasesItOnExhaustion() throws Exception {
        String name = "iterator_pages";
        SearchSqlTrace source = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(source)) {
            prepare(client, name, 2100, "page");
            try (OpenGaussQueryIterator iterator =
                            client.queryIterator(request(name).batchSize(37).limit(-1).build());
                    Connection borrowed = source.latestConnection()) {
                try (Statement query = borrowed.createStatement();
                        ResultSet rows =
                                query.executeQuery(
                                        "SELECT is_holdable,is_scrollable,statement FROM pg_cursors"
                                                + " WHERE name LIKE '_og_mj_cursor_%'")) {
                    assertTrue(rows.next());
                    assertEquals(false, rows.getBoolean(1));
                    assertEquals(false, rows.getBoolean(2));
                    assertTrue(rows.getString(3).contains("DECLARE"));
                    assertEquals(false, rows.next());
                }
                long expected = 1L;
                for (int batch = 0; batch < 57; batch++) {
                    List<QueryResultsWrapper.RowRecord> page = iterator.next();
                    assertEquals(batch == 56 ? 28 : 37, page.size());
                    for (QueryResultsWrapper.RowRecord row : page) {
                        assertEquals(expected++, row.get("custom_key"));
                    }
                }
                assertEquals(2101, expected);
                assertTrue(iterator.next().isEmpty());
                assertTrue(borrowed.isClosed());
            }
        }
    }

    @Test
    public void eightLeaseLimitAndClientCloseReleaseEveryBorrowedConnection() throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        List<Connection> borrowed = new ArrayList<>();
        OpenGaussMilvusClient client = TestConnections.client(source);
        try {
            prepare(client, "iterator_quota", 12, "quota");
            List<OpenGaussQueryIterator> iterators = new ArrayList<>();
            for (int index = 0; index < 8; index++) {
                iterators.add(client.queryIterator(request("iterator_quota").build()));
                borrowed.add(source.latestConnection());
            }
            assertThrows(
                    OpenGaussMilvusException.class,
                    () -> client.queryIterator(request("iterator_quota").build()));
            iterators.get(0).close();
            assertTrue(borrowed.get(0).isClosed());
            client.queryIterator(request("iterator_quota").build());
            borrowed.add(source.latestConnection());
            client.close();
            for (Connection connection : borrowed) {
                assertTrue(connection.isClosed());
            }
            assertThrows(OpenGaussMilvusException.class, () -> iterators.get(1).next());
            client.close();
        } finally {
            client.close();
        }
    }

    @Test
    public void iteratorKeepsItsOriginalLogicalDatabaseAfterClientSwitches() throws Exception {
        String database = "iterator_database";
        String name = "iterator_same_name";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            client.createDatabase(CreateDatabaseReq.builder().databaseName(database).build());
            try {
                prepare(client, name, 4, "root");
                try (OpenGaussQueryIterator root = client.queryIterator(request(name).build())) {
                    client.useDatabase(database);
                    prepare(client, name, 4, "other");
                    assertEquals("root", root.next().get(0).get("title"));
                    try (OpenGaussQueryIterator override =
                            client.queryIterator(request(name).databaseName("default").build())) {
                        assertEquals("root", override.next().get(0).get("title"));
                    }
                    assertEquals(database, client.currentUsedDatabase());
                    client.dropCollection(DropCollectionReq.builder().collectionName(name).build());
                }
            } finally {
                client.useDatabase("default");
                client.dropDatabase(DropDatabaseReq.builder().databaseName(database).build());
            }
        }
    }

    @Test
    public void lifetimeExpiryClosesTheIndependentLeaseAndRejectsFurtherReads() throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(source, 1)) {
            prepare(client, "iterator_deadline", 12, "budget");
            try (OpenGaussQueryIterator iterator =
                            client.queryIterator(
                                    request("iterator_deadline").batchSize(2).build());
                    Connection borrowed = source.latestConnection()) {
                Thread.sleep(1100);
                OpenGaussMilvusException failure =
                        assertThrows(OpenGaussMilvusException.class, () -> iterator.next());
                assertEquals("HYT00", failure.getSqlState());
                assertTrue(borrowed.isClosed());
                assertThrows(OpenGaussMilvusException.class, () -> iterator.next());
                iterator.close();
            }
        }
    }

    @Test
    public void invalidCursorOptionsAreRejectedBeforeBorrowingAnotherConnection() throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(source);
                Connection initial = source.latestConnection()) {
            rejectInvalid(client);
            assertTrue(initial == source.latestConnection());
        }
    }

    @Test
    public void failedCommitEndsCursorEvenWhenLocalCloseFails() throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(source)) {
            String name = "iterator_commit_cleanup";
            prepare(client, name, 2, "retained");
            SearchSqlTrace.ConnectionProbe main = source.latestConnectionProbe();
            source.beforeCommit(connection -> {
                if (main.observes(connection)) {
                    throw new java.sql.SQLException("secret commit receipt", "08006");
                }
            });
            java.util.concurrent.atomic.AtomicInteger releaseAttempts =
                    new java.util.concurrent.atomic.AtomicInteger();
            source.beforeClose(connection -> {
                if (!main.observes(connection) && releaseAttempts.getAndIncrement() == 0) {
                    throw new IllegalStateException("secret pool detail");
                }
            });
            OpenGaussMilvusException failure = assertThrows(OpenGaussMilvusException.class,
                    () -> client.queryIterator(request(name).limit(-1).build()));
            assertEquals("unknown", failure.getCommitOutcome());
            assertEquals("08006", failure.getSqlState());
            SearchSqlTrace.ConnectionProbe cursor = source.latestConnectionProbe();
            assertTrue(!cursor.observesSameConnection(main) && cursor.isClosed());
            client.close();
            assertTrue(cursor.isClosed());
            assertEquals(0, activeIteratorCount(client));
        }
    }

    private static int activeIteratorCount(OpenGaussMilvusClient client) throws Exception {
        // A closed client cannot expose its slot count through another iterator request.
        java.lang.reflect.Field registry = OpenGaussMilvusClient.class.getDeclaredField("iterators");
        registry.setAccessible(true);
        Object owner = registry.get(client);
        java.lang.reflect.Field entries = owner.getClass().getDeclaredField("entries");
        entries.setAccessible(true);
        return Collection.class.cast(entries.get(owner)).size();
    }

    @Test
    public void failedCursorReturnDoesNotPreventClosingOtherIterators() throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        String name = "iterator_failed_return";
        try (OpenGaussMilvusClient client = TestConnections.client(source)) {
            prepare(client, name, 2, "retained");
            client.queryIterator(request(name).limit(-1).build());
            SearchSqlTrace.ConnectionProbe failing = source.latestConnectionProbe();
            AtomicInteger failures = new AtomicInteger();
            AtomicInteger otherCloses = new AtomicInteger();
            OpenGaussQueryIterator otherIterator = client.queryIterator(request(name).limit(-1).build());
            SearchSqlTrace.ConnectionProbe other = source.latestConnectionProbe();
            source.beforeClose(connection -> {
                if (failing.observes(connection) && failures.getAndIncrement() == 0) {
                    throw new IllegalStateException("secret in driver error");
                }
                if (other.observes(connection)) {
                    otherCloses.incrementAndGet();
                }
            });
            OpenGaussMilvusException failure = closeAndCheckOtherCursor(client, other, otherIterator);
            assertFalse(failure.getCause().toString().contains("secret"));
            assertTrue(failing.isClosed());
            assertEquals(1, otherCloses.get());
            client.close();
            assertTrue(failing.isClosed());
            assertEquals(1, otherCloses.get());
            assertEquals(0, activeIteratorCount(client));
        }
    }

    private static OpenGaussMilvusException closeAndCheckOtherCursor(OpenGaussMilvusClient client,
            SearchSqlTrace.ConnectionProbe other, OpenGaussQueryIterator otherIterator)
            throws java.sql.SQLException {
        OpenGaussMilvusException failure = assertThrows(OpenGaussMilvusException.class, client::close);
        assertTrue(other.isClosed());
        assertThrows(OpenGaussMilvusException.class, otherIterator::next);
        return failure;
    }

    @Test
    public void finiteIteratorPagesAfterDeadlineWithoutBorrowingCursor() throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(source, 1)) {
            String name = "iterator_finite_snapshot";
            prepare(client, name, 6, "before");
            SearchSqlTrace.ConnectionProbe primary = source.latestConnectionProbe();
            try (OpenGaussQueryIterator iterator = client.queryIterator(
                    request(name).batchSize(1).limit(2).build())) {
                assertTrue(primary.observesSameConnection(source.latestConnectionProbe()));
                client.upsert(io.milvus.v2.service.vector.request.UpsertReq.builder()
                        .collectionName(name).data(Arrays.asList(InsertIT.row(1, "after"),
                                InsertIT.row(2, "after"))).build());
                Thread.sleep(1100);
                assertEquals("before", iterator.next().get(0).get("title"));
                assertEquals("before", iterator.next().get(0).get("title"));
                assertTrue(iterator.next().isEmpty());
            }
        }
    }

    private static void rejectInvalid(OpenGaussMilvusClient client) {
        assertThrows(
                OpenGaussMilvusException.class,
                () -> client.queryIterator(request("missing").batchSize(0).build()));
        assertThrows(
                OpenGaussMilvusException.class,
                () -> client.queryIterator(request("missing").limit(0).build()));
        assertThrows(
                OpenGaussMilvusException.class,
                () -> client.queryIterator(request("missing").ignoreGrowing(true).build()));
    }

    @Test
    public void aRealInFlightFetchUsesTheSameLifetimeBudget() throws Exception {
        try (Connection owned = IntegrationSupport.observer();
                CursorLease lease = TestConnections.cursor(owned, 1, null)) {
            lease.declare(
                    "SELECT pg_sleep(0.45) FROM generate_series(1,3)",
                    Collections.emptyList(), sql -> null);
            OpenGaussMilvusException failed =
                    assertThrows(
                            OpenGaussMilvusException.class,
                            () -> lease.fetch(3, rows -> Boolean.TRUE));
            assertEquals("57014", failed.getSqlState());
            assertTrue(owned.isClosed());
        }
    }

    @Test
    public void exactFullPageKeepsTheCursorUntilTheEmptyFetch() throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        String name = "iterator_full_page";
        try (OpenGaussMilvusClient client = TestConnections.client(source)) {
            prepare(client, name, 2, "page");
            try (OpenGaussQueryIterator iterator =
                    client.queryIterator(request(name).batchSize(2).limit(-1).build())) {
                SearchSqlTrace.ConnectionProbe lease = source.latestConnectionProbe();
                assertEquals(2, iterator.next().size());
                assertFalse(lease.isClosed());
                assertTrue(iterator.next().isEmpty());
                assertTrue(lease.isClosed());
                assertTrue(iterator.next().isEmpty());
            }
        }
    }

    @Test
    public void concurrentCloseWaitsForNextAndReleasesItsLeaseOnce() throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        java.util.concurrent.CountDownLatch entered = new java.util.concurrent.CountDownLatch(1);
        java.util.concurrent.CountDownLatch release = new java.util.concurrent.CountDownLatch(1);
        try (OpenGaussMilvusClient client = TestConnections.client(source)) {
            prepare(client, "iterator_race", 12, "race");
            try (OpenGaussQueryIterator iterator =
                    client.queryIterator(request("iterator_race").build())) {
                source.beforeFetch(() -> waitBeforeFetch(entered, release));
                race(iterator, iterator::close, 3, entered, release);
                assertTrue(source.latestConnection().isClosed());
                assertThrows(OpenGaussMilvusException.class, () -> iterator.next());
            }
        }
    }

    @Test
    public void clientCloseLetsAnInFlightFetchReleaseItsRegistrySlot() throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        java.util.concurrent.CountDownLatch entered = new java.util.concurrent.CountDownLatch(1);
        java.util.concurrent.CountDownLatch release = new java.util.concurrent.CountDownLatch(1);
        try (OpenGaussMilvusClient client = TestConnections.client(source)) {
            prepare(client, "iterator_close_exhaustion", 2, "race");
            try (OpenGaussQueryIterator iterator =
                    client.queryIterator(request("iterator_close_exhaustion").limit(-1).build())) {
                source.beforeFetch(() -> waitBeforeFetch(entered, release));
                race(iterator, client::close, 2, entered, release);
                assertTrue(iterator.next().isEmpty());
                assertTrue(source.latestConnectionProbe().isClosed());
                assertEquals(0, activeIteratorCount(client));
            }
        }
    }

    private static void waitBeforeFetch(
            java.util.concurrent.CountDownLatch entered,
            java.util.concurrent.CountDownLatch release) {
        entered.countDown();
        try {
            if (!release.await(10, java.util.concurrent.TimeUnit.SECONDS)) {
                throw new IllegalStateException("Fetch test handoff timed out");
            }
        } catch (InterruptedException failure) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException(failure);
        }
    }

    private static void race(
            OpenGaussQueryIterator iterator,
            Runnable closeAction,
            int pageSize,
            java.util.concurrent.CountDownLatch entered,
            java.util.concurrent.CountDownLatch release)
            throws Exception {
        java.util.concurrent.ExecutorService workers =
                org.opengauss.milvus.TestConnections.fixedPool(2);
        try {
            java.util.concurrent.Future<List<QueryResultsWrapper.RowRecord>> next =
                    workers.submit(iterator::next);
            assertTrue(entered.await(5, java.util.concurrent.TimeUnit.SECONDS));
            java.util.concurrent.CountDownLatch closing =
                    new java.util.concurrent.CountDownLatch(1);
            java.util.concurrent.Future<?> close =
                    workers.submit(
                            () -> {
                                closing.countDown();
                                closeAction.run();
                            });
            assertTrue(closing.await(5, java.util.concurrent.TimeUnit.SECONDS));
            assertThrows(
                    java.util.concurrent.TimeoutException.class,
                    () -> close.get(100, java.util.concurrent.TimeUnit.MILLISECONDS));
            release.countDown();
            assertEquals(pageSize, next.get(5, java.util.concurrent.TimeUnit.SECONDS).size());
            close.get(5, java.util.concurrent.TimeUnit.SECONDS);
        } finally {
            release.countDown();
            workers.shutdownNow();
            assertTrue(workers.awaitTermination(5, java.util.concurrent.TimeUnit.SECONDS));
        }
    }

    private static QueryIteratorReq.QueryIteratorReqBuilder request(String name) {
        return QueryIteratorReq.builder()
                .collectionName(name)
                .batchSize(3)
                .outputFields(Arrays.asList("custom_key", "title"));
    }

    private static void prepare(
            OpenGaussMilvusClient client, String name, int count, String title) {
        client.createCollection(SchemaTest.request(name, DataType.Int64, false));
        List<JsonObject> rows = new ArrayList<>();
        for (int index = 1; index <= count; index++) {
            rows.add(InsertIT.row(index, title));
        }
        client.insert(InsertReq.builder().collectionName(name).data(rows).build());
        QueryIT.load(client, name);
    }
}
