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
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNotSame;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.GetCollectionStatsReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.Collections;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Terminates only an owned backend at a real commit boundary and verifies recovery without replay.
 *
 * @since 0.1.0
 */
public class ConnectionFaultIT {
    @Test
    public void explicitDriverPathsResolveTheSameRoot() {
        String name = "driver_path_probe";
        try (OpenGaussMilvusClient creator = IntegrationSupport.client();
                OpenGaussMilvusClient reader = IntegrationSupport.clientWithPath(
                        "options", "-c search_path=" + IntegrationSupport.schemaName())) {
            creator.createCollection(SchemaTest.request(name, DataType.Int64, false));
            assertTrue(reader.listCollections().getCollectionNames().contains(name));
        }
    }

    @Test
    public void currentSchemaInitializationSharesTheStartupBudget() throws Exception {
        try (Connection raw = IntegrationSupport.observer()) {
            Connection delayed = delayedSchema(raw);
            long started = System.nanoTime();
            OpenGaussMilvusException failure = assertThrows(OpenGaussMilvusException.class,
                    () -> TestConnections.session(delayed, 1));
            long elapsedMillis = java.util.concurrent.TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - started);
            assertTrue(elapsedMillis < 2500L);
            assertTrue("HYT00".equals(failure.getSqlState()) || "57014".equals(failure.getSqlState()));
            long cleanupDeadline = System.nanoTime() + java.util.concurrent.TimeUnit.SECONDS.toNanos(4);
            while (!raw.isClosed() && System.nanoTime() < cleanupDeadline) {
                java.util.concurrent.TimeUnit.MILLISECONDS.sleep(20L);
            }
            assertTrue(raw.isClosed());
        }
    }

    private static Connection delayedSchema(Connection raw) {
        Object adapter = java.lang.reflect.Proxy.newProxyInstance(ConnectionFaultIT.class.getClassLoader(),
                new Class<?>[] {Connection.class}, (proxy, method, arguments) -> {
                    if (method.getName().equals("getSchema")) {
                        throw new AssertionError("Schema must be queried through the request budget");
                    }
                    if (method.getName().equals("prepareStatement")
                            && "SELECT current_schema()".equals(arguments[0])) {
                        return raw.prepareStatement("SELECT current_schema(), pg_sleep(3)");
                    }
                    try {
                        return method.invoke(raw, arguments);
                    } catch (java.lang.reflect.InvocationTargetException failure) {
                        throw failure.getCause();
                    }
                });
        assertTrue(adapter instanceof Connection);
        return (Connection) adapter;
    }

    @Test
    public void nativeReleaseClosesTransportAndDropsTrackerAfterLocalFailure() throws Exception {
        try (Connection raw = IntegrationSupport.observer()) {
            org.opengauss.core.BaseConnection nativeConnection = raw.unwrap(org.opengauss.core.BaseConnection.class);
            org.opengauss.core.QueryExecutor executor = nativeConnection.getQueryExecutor();
            java.lang.reflect.Field streamField =
                    org.opengauss.core.QueryExecutorBase.class.getDeclaredField("pgStream");
            streamField.setAccessible(true);
            Object stream = streamField.get(executor);
            assertTrue(stream instanceof org.opengauss.core.PGStream);
            java.net.Socket socket = ((org.opengauss.core.PGStream) stream).getSocket();
            java.util.Properties tracking = new java.util.Properties();
            tracking.setProperty("targetServerType", "secondary");
            tracking.setProperty("forceTargetServerSlave", "true");
            org.opengauss.GlobalConnectionTracker.possessConnectionReference(executor, tracking);
            String host = executor.getHostSpec().toString();
            assertTrue(org.opengauss.GlobalConnectionTracker.getConnections(host).contains(executor));
            org.opengauss.core.BaseConnection failing = localCloseFailure(nativeConnection);
            java.sql.SQLException failure = assertThrows(java.sql.SQLException.class,
                    () -> org.opengauss.milvus.connection.JdbcSession.releaseNative(failing, tracking));
            assertEquals("08006", failure.getSQLState());
            assertTrue(socket.isClosed());
            assertFalse(org.opengauss.GlobalConnectionTracker.getConnections(host).contains(executor));
        }
    }

    private static org.opengauss.core.BaseConnection localCloseFailure(
            org.opengauss.core.BaseConnection nativeConnection) {
        Object adapter = java.lang.reflect.Proxy.newProxyInstance(ConnectionFaultIT.class.getClassLoader(),
                new Class<?>[] {org.opengauss.core.BaseConnection.class}, (proxy, method, arguments) -> {
                    if (method.getName().equals("close")) {
                        throw new java.sql.SQLException("Local cleanup failed before delegate close", "08006");
                    }
                    try {
                        return method.invoke(nativeConnection, arguments);
                    } catch (java.lang.reflect.InvocationTargetException failure) {
                        throw failure.getCause();
                    }
                });
        assertTrue(adapter instanceof org.opengauss.core.BaseConnection);
        return (org.opengauss.core.BaseConnection) adapter;
    }

    @Test
    public void terminatedCommitConnectionBecomesUnknownAndNeverReplays() throws Exception {
        String name = "terminated_commit";
        String database = "terminated_commit_db";
        SearchSqlTrace trace = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(trace);
                Connection observer = IntegrationSupport.observer()) {
            client.createDatabase(io.milvus.v2.service.database.request.CreateDatabaseReq.builder()
                    .databaseName(database).build());
            client.useDatabase(database);
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            QueryIT.load(client, name);
            Connection original = trace.latestConnection();
            long backend = pid(original);
            java.util.concurrent.atomic.AtomicBoolean isTerminated =
                    new java.util.concurrent.atomic.AtomicBoolean();
            trace.beforeCommit(
                    connection -> {
                        if (isTerminated.compareAndSet(false, true)) {
                            assertSame(original, connection);
                            terminate(observer, backend);
                        }
                    });
            assertUnknownCommit(client, name, isTerminated);
            assertSame(original, trace.latestConnection());
            assertEquals(database, client.currentUsedDatabase());
            AtomicReference<Connection> recoveredCommit = new AtomicReference<>();
            trace.afterCommit(recoveredCommit::set);
            assertEquals(Collections.singletonList(18L), client.insert(InsertReq.builder()
                    .collectionName(name).data(Collections.singletonList(InsertIT.row(18L, "after_recovery")))
                    .build()).getPrimaryKeys());
            Connection replacement = trace.latestConnection();
            assertNotNull(replacement);
            assertNotSame(original, replacement);
            assertSame(replacement, recoveredCommit.get());
            assertTrue(original.isClosed());
            assertFalse(replacement.isClosed());
        }
        assertOnlyRecoveredInsertPersisted(database, name);
    }

    private static void assertOnlyRecoveredInsertPersisted(String database, String name)
            throws InterruptedException {
        try (OpenGaussMilvusClient reopened = IntegrationSupport.client()) {
            reopened.useDatabase(database);
            assertEquals(
                    1L,
                    reopened.getCollectionStats(
                                    GetCollectionStatsReq.builder().collectionName(name).build())
                            .getNumOfEntities()
                            .longValue());
            assertEquals(1, reopened.query(QueryReq.builder()
                    .collectionName(name).ids(Collections.singletonList(18L)).build())
                    .getQueryResults().size());
        }
    }

    private static void assertUnknownCommit(OpenGaussMilvusClient client, String collection,
            java.util.concurrent.atomic.AtomicBoolean isTerminated) {
        OpenGaussMilvusException failure =
                assertThrows(
                        OpenGaussMilvusException.class,
                        () ->
                                client.insert(
                                        InsertReq.builder()
                                                .collectionName(collection)
                                                .data(
                                                        Collections.singletonList(
                                                                InsertIT.row(
                                                                        17L, "not_committed")))
                                                .build()));
        assertTrue(isTerminated.get());
        assertEquals("unknown", failure.getCommitOutcome());
        assertTrue(
                failure.getSqlState() != null
                        && (failure.getSqlState().startsWith("08")
                                || "57P01".equals(failure.getSqlState())));
        assertFalse(failure.isRetryable());
        assertFalse(client.isClosed());
        assertTrue(failure.getCause() instanceof java.sql.SQLException);
    }

    private static long pid(Connection connection) throws Exception {
        try (Statement query = connection.createStatement();
                ResultSet rows = query.executeQuery("SELECT pg_backend_pid()")) {
            rows.next();
            return rows.getLong(1);
        } finally {
            connection.commit();
        }
    }

    private static void terminate(Connection observer, long backend) throws java.sql.SQLException {
        try (PreparedStatement query =
                observer.prepareStatement("SELECT pg_terminate_backend(?)")) {
            query.setLong(1, backend);
            try (ResultSet rows = query.executeQuery()) {
                rows.next();
                if (!rows.getBoolean(1)) {
                    throw new java.sql.SQLException("Owned backend termination was rejected");
                }
            }
        }
    }
}
