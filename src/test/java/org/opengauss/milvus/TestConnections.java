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

import org.opengauss.core.BaseConnection;
import org.opengauss.core.QueryExecutor;
import org.opengauss.milvus.connection.CursorLease;
import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.iterator.IteratorRegistry.Registration;

import java.lang.reflect.Constructor;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.lang.reflect.Proxy;
import java.sql.Connection;
import java.sql.SQLException;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Properties;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Supplier;
import javax.sql.DataSource;

/**
 * Test-only adapters for injecting SQL faults without a public production DataSource API.
 *
 * @since 0.1.0
 */
public final class TestConnections {
    /**
     * Sentinel returned by {@link ConnectionInterceptor} to delegate to the underlying connection.
     */
    public static final Object DELEGATE = new Object();

    private TestConnections() {
    }

    /**
     * Uses the supported configuration constructor.
     *
     * @param config native driver settings
     * @return configured client
     */
    public static OpenGaussMilvusClient client(JdbcConnectionConfig config) {
        return new OpenGaussMilvusClient(config);
    }

    /**
     * Creates a fixed-size test executor backed by {@link java.util.concurrent.ThreadPoolExecutor}.
     *
     * @param threads positive worker thread count
     * @return a new executor service for test concurrency scenarios
     */
    public static java.util.concurrent.ExecutorService fixedPool(int threads) {
        return new java.util.concurrent.ThreadPoolExecutor(
                threads,
                threads,
                0L,
                java.util.concurrent.TimeUnit.MILLISECONDS,
                new java.util.concurrent.LinkedBlockingQueue<>());
    }

    /**
     * Creates a single-worker test executor backed by {@link java.util.concurrent.ThreadPoolExecutor}.
     *
     * @return a new single-thread executor service for test concurrency scenarios
     */
    public static java.util.concurrent.ExecutorService singleWorker() {
        return fixedPool(1);
    }

    /**
     * Creates a test client with a default request budget.
     *
     * @param source test connection source
     * @return test client
     */
    public static OpenGaussMilvusClient client(DataSource source) {
        return client(source, 30);
    }

    /**
     * Creates a test client with a request budget.
     *
     * @param source test connection source
     * @param timeout request budget in seconds
     * @return test client
     */
    public static OpenGaussMilvusClient client(DataSource source, int timeout) {
        return client(source, timeout, WriteOptions.DEFAULT);
    }

    /**
     * Reflects into private client wiring for SQL fault injection.
     *
     * @param source test connection source
     * @param timeout request budget in seconds
     * @param options write settings
     * @return test client
     */
    public static OpenGaussMilvusClient client(DataSource source, int timeout, WriteOptions options) {
        return client(source, timeout, options,
                JdbcConnectionConfig.DEFAULT_MAX_CONNECTIONS,
                JdbcConnectionConfig.DEFAULT_ASYNC_QUEUE_CAPACITY);
    }

    /**
     * Reflects into private client wiring with explicit main pool and async queue limits.
     *
     * @param source test connection source
     * @param timeout request budget in seconds
     * @param maxConnections positive main pool limit
     * @param asyncQueueCapacity positive async queue capacity
     * @return test client
     */
    public static OpenGaussMilvusClient client(
            DataSource source, int timeout, int maxConnections, int asyncQueueCapacity) {
        return client(source, timeout, WriteOptions.DEFAULT, maxConnections, asyncQueueCapacity);
    }

    /**
     * Reflects into private client wiring with explicit options, pool limit, and async queue capacity.
     *
     * @param source test connection source
     * @param timeout request budget in seconds
     * @param options write settings
     * @param maxConnections positive main pool limit
     * @param asyncQueueCapacity positive async queue capacity
     * @return test client
     */
    public static OpenGaussMilvusClient client(
            DataSource source, int timeout, WriteOptions options,
            int maxConnections, int asyncQueueCapacity) {
        try {
            Constructor<OpenGaussMilvusClient> constructor = OpenGaussMilvusClient.class.getDeclaredConstructor(
                    JdbcSession.ConnectionSource.class, int.class, int.class, WriteOptions.class,
                    Properties.class, String.class, int.class, int.class);
            constructor.setAccessible(true);
            return constructor.newInstance(
                    factory(source), timeout, timeout, options, new Properties(),
                    null, maxConnections, asyncQueueCapacity);
        } catch (InvocationTargetException failure) {
            throw propagate(failure.getCause());
        } catch (ReflectiveOperationException failure) {
            throw new AssertionError(failure);
        }
    }

    /**
     * Creates a session from a test data source.
     *
     * @param source test connection source
     * @param timeout request budget in seconds
     * @return test session
     */
    public static JdbcSession session(DataSource source, int timeout) {
        return new JdbcSession(factory(source), timeout, timeout, new Properties());
    }

    /**
     * Creates a session from a test data source with explicit main connection pool limit.
     *
     * @param source test connection source
     * @param timeout request budget in seconds
     * @param maxConnections positive main pool limit
     * @return test session
     */
    public static JdbcSession session(DataSource source, int timeout, int maxConnections) {
        return new JdbcSession(factory(source), timeout, timeout, new Properties(), null, maxConnections);
    }

    /**
     * Creates a session from a test data source with an explicit root SQL schema.
     *
     * @param source test connection source
     * @param timeout request budget in seconds
     * @param rootSchema explicit root SQL schema
     * @return test session
     */
    public static JdbcSession session(DataSource source, int timeout, String rootSchema) {
        return new JdbcSession(factory(source), timeout, timeout, new Properties(), rootSchema);
    }

    /**
     * Wraps a test data source so callers can observe or customize each opened connection.
     *
     * @param base underlying data source
     * @param customizer callback receiving the raw connection and 1-based borrow index
     * @return wrapped data source
     */
    public static DataSource interceptDataSource(DataSource base, ConnectionCustomizer customizer) {
        AtomicInteger borrows = new AtomicInteger();
        return DataSource.class.cast(Proxy.newProxyInstance(
                TestConnections.class.getClassLoader(),
                new Class<?>[] {DataSource.class},
                (proxy, method, args) -> {
                    if (!"getConnection".equals(method.getName())) {
                        throw new AssertionError(method.getName());
                    }
                    int index = borrows.incrementAndGet();
                    return customizer.wrap(base.getConnection(), index);
                }));
    }

    /**
     * Wraps a raw JDBC connection so a test interceptor can inspect or override JDBC calls.
     *
     * @param raw underlying connection
     * @param interceptor method-level hook returning {@link #DELEGATE} to invoke {@code raw}
     * @return wrapped connection
     */
    public static Connection interceptConnection(Connection raw, ConnectionInterceptor interceptor) {
        return Connection.class.cast(Proxy.newProxyInstance(
                TestConnections.class.getClassLoader(),
                new Class<?>[] {Connection.class},
                (proxy, method, args) -> {
                    List<Object> argList = args == null ? Collections.emptyList() : Arrays.asList(args);
                    Object intercepted = interceptor.intercept(raw, method, argList);
                    if (intercepted != DELEGATE) {
                        return intercepted;
                    }
                    try {
                        return method.invoke(raw, args);
                    } catch (InvocationTargetException failure) {
                        throw failure.getTargetException();
                    }
                }));
    }

    /**
     * Wraps a test data source to stub logical database catalog lookups for a second namespace.
     *
     * @param base underlying data source
     * @param secondDb logical database name
     * @param secondSchema physical schema backing {@code secondDb}
     * @param isStrictPureSelect whether to fail if any lock or DDL is emitted on resolution
     * @return namespace-aware test data source
     */
    public static DataSource namespaceAwareSource(
            DataSource base, String secondDb, String secondSchema, boolean isStrictPureSelect) {
        return interceptDataSource(base, (raw, index) -> interceptConnection(raw, (conn, method, args) -> {
            if ("prepareStatement".equals(method.getName()) && !args.isEmpty()
                    && args.get(0) instanceof String) {
                return stubNamespaceQuery(
                        conn, (String) args.get(0), secondDb, secondSchema, isStrictPureSelect);
            }
            return DELEGATE;
        }));
    }

    private static Object stubNamespaceQuery(
            Connection raw, String sql, String secondDb, String secondSchema, boolean isStrictPureSelect)
            throws SQLException {
        if (isStrictPureSelect && (sql.contains("pg_advisory_xact_lock")
                || (sql.startsWith("LOCK TABLE ") && sql.contains("_og_milvus_databases"))
                || sql.contains("CREATE TABLE "))) {
            throw new AssertionError("DatabaseCatalog.resolve must be pure SELECT: " + sql);
        }
        if (sql.contains("c.relkind, obj_description(c.oid,'pg_class')")) {
            return raw.prepareStatement(
                    "SELECT 'r', 'og_milvus:v1:catalog:databases'"
                            + " WHERE ? IS NOT NULL AND ? IS NOT NULL");
        }
        if (sql.contains("SELECT physical_schema FROM ") && sql.contains("_og_milvus_databases")) {
            return raw.prepareStatement(
                    "SELECT CASE WHEN ? = '" + secondDb + "' THEN '" + secondSchema + "' ELSE '' END");
        }
        if (sql.contains("obj_description(oid,'pg_namespace')")) {
            return raw.prepareStatement(
                    "SELECT CASE WHEN ? = '" + secondSchema
                            + "' THEN 'og_milvus:v1:database:"
                            + secondSchema.substring("_og_db_".length()) + "' ELSE NULL END");
        }
        return DELEGATE;
    }

    /**
     * Creates a session around an already opened test connection.
     *
     * @param connection test-owned connection
     * @param timeout request budget in seconds
     * @return test session
     */
    public static JdbcSession session(Connection connection, int timeout) {
        return new JdbcSession(deadline -> nativeConnection(connection), timeout, timeout,
                new Properties(), null, 1);
    }

    /**
     * Creates a session using a test factory.
     *
     * @param source test factory
     * @param timeout request budget in seconds
     * @return test session
     */
    public static JdbcSession session(Supplier<Connection> source, int timeout) {
        return new JdbcSession(deadline -> nativeConnection(source.get()), timeout, timeout, new Properties());
    }

    private static JdbcSession.ConnectionSource factory(DataSource source) {
        return deadline -> {
            try {
                return nativeConnection(source.getConnection());
            } catch (SQLException failure) {
                throw org.opengauss.milvus.connection.JdbcDiagnostics.failure(
                        "Test JDBC connection failed", failure, "not_started");
            }
        };
    }

    private static BaseConnection nativeConnection(Connection connection) {
        QueryExecutor nativeExecutor = nativeExecutor(connection);
        Object adapter = Proxy.newProxyInstance(TestConnections.class.getClassLoader(),
                new Class<?>[] {BaseConnection.class}, (proxy, method, args) -> {
                    if (method.getName().equals("getQueryExecutor")) {
                        return nativeExecutor;
                    }
                    try {
                        return method.invoke(connection, args);
                    } catch (InvocationTargetException failure) {
                        throw failure.getCause();
                    }
                });
        if (!(adapter instanceof BaseConnection)) {
            throw new AssertionError("Native test adapter was not created");
        }
        return (BaseConnection) adapter;
    }

    private static QueryExecutor nativeExecutor(Connection connection) {
        try {
            if (connection.isWrapperFor(BaseConnection.class)) {
                return connection.unwrap(BaseConnection.class).getQueryExecutor();
            }
            Object adapter = Proxy.newProxyInstance(TestConnections.class.getClassLoader(),
                    new Class<?>[] {QueryExecutor.class}, (executor, action, values) -> null);
            if (!(adapter instanceof QueryExecutor)) {
                throw new AssertionError("Expected the test executor adapter");
            }
            return (QueryExecutor) adapter;
        } catch (SQLException failure) {
            throw org.opengauss.milvus.connection.JdbcDiagnostics.failure(
                    "Cannot resolve test native executor", failure, "not_started");
        }
    }

    /**
     * Initializes a cursor using the package-private success-only constructor.
     *
     * @param connection fresh test connection
     * @param timeout cursor lifetime budget
     * @param registration optional owner registration
     * @return initialized cursor
     */
    public static CursorLease cursor(Connection connection, int timeout, Registration registration) {
        BaseConnection nativeConnection = nativeConnection(connection);
        try {
            Constructor<SqlContext> sqlConstructor = SqlContext.class.getDeclaredConstructor(
                    Connection.class, int.class);
            sqlConstructor.setAccessible(true);
            SqlContext sql = sqlConstructor.newInstance(nativeConnection, timeout);
            Method initialize = CursorLease.class.getDeclaredMethod("initialize",
                    Connection.class, SqlContext.class, int.class, long.class);
            initialize.setAccessible(true);
            initialize.invoke(null, nativeConnection, sql, timeout, 0L);
            Constructor<CursorLease> constructor = CursorLease.class.getDeclaredConstructor(
                    BaseConnection.class, SqlContext.class, Properties.class);
            constructor.setAccessible(true);
            CursorLease lease = constructor.newInstance(nativeConnection, sql, new Properties());
            if (registration != null) {
                registration.retain(lease);
            }
            return lease;
        } catch (InvocationTargetException failure) {
            release(nativeConnection, failure.getCause());
            throw propagate(failure.getCause());
        } catch (ReflectiveOperationException failure) {
            release(nativeConnection, failure);
            throw new AssertionError(failure);
        }
    }

    /**
     * Wraps a test connection in a CursorLease without running openGauss-only timeout SQL.
     *
     * @param connection fresh test connection
     * @param timeout cursor budget in seconds
     * @return cursor lease backed by the test connection
     */
    public static CursorLease uninitializedCursor(Connection connection, int timeout) {
        BaseConnection nativeConnection = nativeConnection(connection);
        try {
            Constructor<SqlContext> sqlConstructor = SqlContext.class.getDeclaredConstructor(
                    Connection.class, int.class);
            sqlConstructor.setAccessible(true);
            SqlContext sql = sqlConstructor.newInstance(nativeConnection, timeout);
            Constructor<CursorLease> constructor = CursorLease.class.getDeclaredConstructor(
                    BaseConnection.class, SqlContext.class, Properties.class);
            constructor.setAccessible(true);
            return constructor.newInstance(nativeConnection, sql, new Properties());
        } catch (InvocationTargetException failure) {
            release(nativeConnection, failure.getCause());
            throw propagate(failure.getCause());
        } catch (ReflectiveOperationException failure) {
            release(nativeConnection, failure);
            throw new AssertionError(failure);
        }
    }

    private static void release(BaseConnection connection, Throwable failure) {
        try {
            JdbcSession.releaseNative(connection, new Properties());
        } catch (SQLException cleanup) {
            failure.addSuppressed(cleanup);
        }
    }

    private static RuntimeException propagate(Throwable failure) {
        if (failure instanceof Error) {
            throw (Error) failure;
        }
        if (failure instanceof RuntimeException) {
            return (RuntimeException) failure;
        }
        throw new AssertionError(failure);
    }

    /**
     * Customizes each physical connection opened from a test {@link DataSource}.
     *
     * @since 0.1.0
     */
    @FunctionalInterface
    public interface ConnectionCustomizer {
        /**
         * Wraps or observes a freshly opened connection.
         *
         * @param raw the underlying connection
         * @param borrowIndex 1-based borrow sequence number
         * @return connection returned to the session
         * @throws SQLException if wrapping fails
         */
        Connection wrap(Connection raw, int borrowIndex) throws SQLException;
    }

    /**
     * Intercepts JDBC method invocations on a proxied test connection.
     *
     * @since 0.1.0
     */
    @FunctionalInterface
    public interface ConnectionInterceptor {
        /**
         * Handles a JDBC call or returns {@link #DELEGATE} to forward to {@code raw}.
         *
         * @param raw underlying connection
         * @param method invoked JDBC method
         * @param args invocation arguments
         * @return intercepted return value or {@link #DELEGATE}
         * @throws SQLException if the interceptor simulates a SQL failure
         */
        Object intercept(Connection raw, Method method, List<Object> args) throws SQLException;
    }
}
