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
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryReq;

import org.junit.runner.JUnitCore;
import org.junit.runner.Result;
import org.junit.runner.notification.Failure;
import org.opengauss.ds.PGSimpleDataSource;
import org.opengauss.milvus.JdbcConnectionConfig;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.TestConnections;

import java.io.IOException;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Properties;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Explicit real-database runner. Connection properties arrive on standard input, never in test reports.
 *
 * @since 0.1.0
 */
public final class IntegrationSupport {
    private static final Properties SETTINGS = new Properties();
    private static final String SCHEMA =
            "java_sdk_" + UUID.randomUUID().toString().replace("-", "");

    private static final Class<?>[] INTEGRATION_TESTS = {
            CollectionIT.class,
            IndexIT.class,
            AnnIT.class,
            Bm25IT.class,
            Bm25LifecycleIT.class,
            ReviewSafetyIT.class,
            MultiVectorIT.class,
            HybridIT.class,
            AsyncIT.class,
            RequestBoundaryIT.class,
            ConnectionFaultIT.class,
            LifecycleIT.class,
            AnnVectorIT.class,
            BatchSearchIT.class,
            QueryIteratorIT.class,
            SearchIteratorIT.class,
            SearchIteratorVectorIT.class,
            AdvancedSearchIT.class,
            BoundedReadIT.class,
            InsertIT.class,
            NullableIT.class,
            QueryIT.class,
            FilterIT.class,
            DeleteIT.class,
            UpsertIT.class,
            PartialIT.class,
            LowPrecisionIT.class,
            BinaryIT.class,
            SparseIT.class,
            SearchIT.class,
            DatabaseIT.class,
            DatabaseConcurrencyIT.class,
            ConnectionPoolIT.class,
            LockMatrixIT.class,
            AliasIT.class,
            FieldAlterIT.class,
            PartitionIT.class,
            PartitionVectorIT.class,
            ResourceIT.class,
            Pr2ParityIT.class
    };

    private IntegrationSupport() {}

    /**
     * Opens an independent adapter in the disposable test schema.
     *
     * @return a new connected example client
     */
    public static OpenGaussMilvusClient client() {
        return clientWithPath("currentSchema", SCHEMA);
    }

    static OpenGaussMilvusClient clientWithPath(String key, String value) {
        return TestConnections.client(
                JdbcConnectionConfig.builder()
                        .url(SETTINGS.getProperty("url"))
                        .user(SETTINGS.getProperty("user"))
                        .password(SETTINGS.getProperty("password").toCharArray())
                        .driverProperty(key, value)
                        .build());
    }

    /**
     * Opens an independent adapter with explicit pool and async queue limits.
     *
     * @param maxConnections positive main pool limit
     * @param asyncQueueCapacity positive async queue capacity
     * @return a new connected client
     */
    public static OpenGaussMilvusClient client(int maxConnections, int asyncQueueCapacity) {
        return TestConnections.client(
                JdbcConnectionConfig.builder()
                        .url(SETTINGS.getProperty("url"))
                        .user(SETTINGS.getProperty("user"))
                        .password(SETTINGS.getProperty("password").toCharArray())
                        .driverProperty("currentSchema", SCHEMA)
                        .maxConnections(maxConnections)
                        .asyncQueueCapacity(asyncQueueCapacity)
                        .build());
    }

    static OpenGaussMilvusClient client(String applicationName) throws SQLException {
        return client(applicationName,
                JdbcConnectionConfig.DEFAULT_MAX_CONNECTIONS,
                JdbcConnectionConfig.DEFAULT_ASYNC_QUEUE_CAPACITY);
    }

    static OpenGaussMilvusClient client(String applicationName, int maxConnections, int asyncQueueCapacity)
            throws SQLException {
        PGSimpleDataSource source = new PGSimpleDataSource();
        source.setUrl(SETTINGS.getProperty("url"));
        source.setUser(SETTINGS.getProperty("user"));
        source.setPassword(SETTINGS.getProperty("password"));
        source.setCurrentSchema(SCHEMA);
        source.setApplicationName(applicationName);
        return TestConnections.client(source, 30, maxConnections, asyncQueueCapacity);
    }

    static void awaitClientWait(AtomicReference<Thread> worker, String method)
            throws InterruptedException {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2);
        do {
            Thread thread = worker.get();
            if (thread != null) {
                Thread.State state = thread.getState();
                // A finished task can leave its worker waiting on the executor queue.
                if ((state == Thread.State.WAITING || state == Thread.State.TIMED_WAITING)
                        && Arrays.stream(thread.getStackTrace()).anyMatch(frame ->
                                OpenGaussMilvusClient.class.getName().equals(frame.getClassName())
                                        && method.equals(frame.getMethodName()))) {
                    return;
                }
            }
            Thread.sleep(10);
        } while (System.nanoTime() < deadline);
        fail(method + " did not wait behind the active SQL operation");
    }

    static String jdbcUrl() {
        return SETTINGS.getProperty("url");
    }

    static String jdbcUser() {
        return SETTINGS.getProperty("user");
    }

    static String schemaName() {
        return SCHEMA;
    }

    static long backendPid(Connection connection) throws SQLException {
        try (Statement query = connection.createStatement();
                ResultSet rows = query.executeQuery("SELECT pg_backend_pid()")) {
            rows.next();
            return rows.getLong(1);
        }
    }

    static void lockCatalogExclusive(Connection blocker) throws SQLException {
        blocker.setAutoCommit(false);
        try (Statement lock = blocker.createStatement()) {
            lock.execute("LOCK TABLE _og_milvus_collections IN ACCESS EXCLUSIVE MODE");
        }
    }

    static Set<String> currentRelationLockModes(Connection connection) throws SQLException {
        Set<String> modes = new HashSet<>();
        try (PreparedStatement sql = connection.prepareStatement(
                "SELECT DISTINCT l.mode FROM pg_catalog.pg_locks l"
                        + " JOIN pg_catalog.pg_class c ON c.oid=l.relation"
                        + " JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace"
                        + " WHERE l.pid=pg_backend_pid() AND l.locktype='relation'"
                        + " AND n.nspname <> 'pg_catalog' AND n.nspname <> 'information_schema'")) {
            try (ResultSet rows = sql.executeQuery()) {
                while (rows.next()) {
                    modes.add(rows.getString(1));
                }
            }
        }
        return modes;
    }

    static void installAnalyzePause(
            SearchSqlTrace trace, CountDownLatch inAnalyze, CountDownLatch releaseAnalyze) {
        trace.beforeUtilityExecute(connection -> {
            inAnalyze.countDown();
            try {
                if (!releaseAnalyze.await(10, TimeUnit.SECONDS)) {
                    throw new SQLException("Timed out waiting for concurrent searches during ANALYZE");
                }
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                throw new SQLException("Interrupted", interrupted);
            }
        });
    }

    static AtomicInteger countCopyStages(SearchSqlTrace trace) {
        AtomicInteger stages = new AtomicInteger();
        trace.beforePrepare((connection, sql) -> {
            if (sql.startsWith("CREATE TEMP TABLE _og_mj_copy_")) {
                stages.incrementAndGet();
            }
        });
        return stages;
    }

    static void verifyConcurrentBm25Inserts(
            String name, int rounds, OpenGaussMilvusClient... writers) throws Exception {
        int workerCount = writers.length;
        ExecutorService workers = TestConnections.fixedPool(workerCount);
        CyclicBarrier barrier = new CyclicBarrier(workerCount);
        try {
            Bm25IT.prepare(writers[0], name);
            List<Future<Integer>> tasks = new ArrayList<>(workerCount);
            for (int index = 0; index < workerCount; index++) {
                OpenGaussMilvusClient writer = writers[index];
                long base = (index + 1L) * 1000L;
                tasks.add(workers.submit(() -> {
                    for (int round = 0; round < rounds; round++) {
                        barrier.await(15, TimeUnit.SECONDS);
                        writer.insert(InsertReq.builder()
                                .collectionName(name)
                                .data(Collections.singletonList(
                                        FusionCases.legacyTextRow(base + round, "bm25 round " + round)))
                                .build());
                    }
                    return rounds;
                }));
            }
            for (Future<Integer> task : tasks) {
                assertEquals(Integer.valueOf(rounds), task.get(60, TimeUnit.SECONDS));
            }
            Object total = writers[0].query(QueryReq.builder()
                    .collectionName(name)
                    .outputFields(Collections.singletonList("count(*)"))
                    .build()).getQueryResults().get(0).getEntity().get("count(*)");
            assertEquals(Long.valueOf(3L + (long) workerCount * rounds), total);
            assertFalse(Bm25IT.hits(writers[0], name).isEmpty());
        } finally {
            workers.shutdownNow();
            assertTrue(workers.awaitTermination(5, TimeUnit.SECONDS));
        }
    }

    /**
     * Opens an independent SQL observer in the same disposable schema.
     *
     * @return an independent JDBC connection owned by the caller
     * @throws Exception if the underlying operation cannot complete
     */
    public static Connection observer() throws Exception {
        Properties properties = new Properties();
        properties.setProperty("user", SETTINGS.getProperty("user"));
        properties.setProperty("password", SETTINGS.getProperty("password"));
        properties.setProperty("currentSchema", SCHEMA);
        properties.setProperty("loggerLevel", "OFF");
        return DriverManager.getConnection(SETTINGS.getProperty("url"), properties);
    }

    /**
     * Runs the real openGauss integration classes and removes only this run's generated schema.
     *
     * @param arguments optional integration class name or class name followed by #method
     * @throws Exception if the underlying operation cannot complete
     */
    public static void main(String[] arguments) throws Exception {
        SETTINGS.load(System.in);
        Class.forName("org.opengauss.Driver");
        try (Connection connection = observer();
                Statement statement = connection.createStatement()) {
            statement.execute("CREATE SCHEMA \"" + SCHEMA + "\"");
            try (java.sql.ResultSet row = statement.executeQuery("SELECT version()")) {
                row.next();
                ReportOutput.line("Database: " + row.getString(1));
            }
            ReportOutput.line("Driver: " + connection.getMetaData().getDriverVersion());
        }
        Result result;
        try {
            result = runTests(arguments);
            for (Failure failure : result.getFailures()) {
                ReportOutput.line(redact(failure.toString()));
                if (failure.getException() instanceof org.opengauss.milvus.OpenGaussMilvusException) {
                    org.opengauss.milvus.OpenGaussMilvusException error =
                            (org.opengauss.milvus.OpenGaussMilvusException) failure.getException();
                    ReportOutput.line("  SQLSTATE=" + error.getSqlState()
                            + ", commitOutcome=" + error.getCommitOutcome());
                }
                for (StackTraceElement frame : failure.getException().getStackTrace()) {
                    ReportOutput.line("  at " + frame);
                }
            }
            ReportOutput.line(
                    "Real openGauss: run="
                            + result.getRunCount()
                            + ", failed="
                            + result.getFailureCount()
                            + ", ignored="
                            + result.getIgnoreCount());
        } finally {
            try (Connection connection = observer();
                    Statement statement = connection.createStatement()) {
                statement.execute("DROP SCHEMA \"" + SCHEMA + "\" CASCADE");
            }
            SETTINGS.clear();
        }
        if (!result.wasSuccessful()) {
            throw new IOException("Real openGauss integration failed");
        }
    }

    private static Result runTests(String[] arguments) {
        if (arguments.length == 0) {
            return JUnitCore.runClasses(INTEGRATION_TESTS);
        }
        if (arguments.length != 1) {
            throw new IllegalArgumentException("Expected one optional ClassName#method");
        }
        String[] selection = arguments[0].split("#", 2);
        Class<?> selected = Arrays.stream(INTEGRATION_TESTS)
                .filter(test -> test.getSimpleName().equals(selection[0]))
                .findFirst().orElseThrow(() -> new IllegalArgumentException("Unknown integration class"));
        if (selection.length == 1) {
            return JUnitCore.runClasses(selected);
        }
        return new JUnitCore().run(org.junit.runner.Request.method(selected, selection[1]));
    }

    private static String redact(String text) {
        return text.replace(SETTINGS.getProperty("password"), "<redacted>");
    }
}
