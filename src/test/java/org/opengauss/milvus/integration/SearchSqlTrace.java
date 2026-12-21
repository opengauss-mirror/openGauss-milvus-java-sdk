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

import java.io.PrintWriter;
import java.lang.reflect.InvocationHandler;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.SQLFeatureNotSupportedException;
import java.util.ArrayList;
import java.util.List;
import java.util.logging.Logger;

import javax.sql.DataSource;

/**
 * Delegates every SQL operation to real JDBC and captures only search SQL and bound values.
 *
 * @since 0.1.0
 */
final class SearchSqlTrace implements DataSource {
    private final java.util.function.Consumer<Connection> afterFirstSearch;
    private final java.util.concurrent.atomic.AtomicReference<Connection> initialConnection =
            new java.util.concurrent.atomic.AtomicReference<>();
    private Connection observedConnection;
    private volatile SqlAction beforeCommit = connection -> {};
    private volatile SqlAction beforeClose = connection -> {};
    private volatile SqlAction beforeRollback = connection -> {};
    private volatile SqlAction beforeUtilityExecute = connection -> {};
    private volatile SqlAction afterCommit = connection -> {};
    private volatile SqlTextAction beforePrepare = (connection, sql) -> {};
    private volatile SqlAction beforeExecuteFetch = connection -> {};

    private volatile Runnable beforeFetch = () -> {};
    private final java.util.concurrent.atomic.AtomicBoolean hasObservedSearch =
            new java.util.concurrent.atomic.AtomicBoolean();
    private String command;
    private List<Object> values = new ArrayList<>();
    private PrintWriter writer;
    private int loginTimeout;

    SearchSqlTrace() {
        this(connection -> {});
    }

    SearchSqlTrace(Runnable action) {
        this(connection -> action.run());
    }

    SearchSqlTrace(java.util.function.Consumer<Connection> action) {
        afterFirstSearch = action;
    }

    SearchSqlTrace(Connection prepared) {
        this();
        initialConnection.set(prepared);
    }

    @Override
    public Connection getConnection() throws SQLException {
        try {
            Connection actual = initialConnection.getAndSet(null);
            if (actual == null) {
                actual = IntegrationSupport.observer();
            }
            observedConnection = actual;
            return Connection.class.cast(
                    Proxy.newProxyInstance(
                            Connection.class.getClassLoader(),
                            new Class<?>[] {Connection.class},
                            traceConnection(actual)));
        } catch (SQLException failure) {
            throw failure;
        } catch (Exception failure) {
            throw new SQLException("Cannot create real SQL observer", failure);
        }
    }

    private InvocationHandler traceConnection(Connection actual) {
        InvocationHandler jdbc = jdbcCalls(actual);
        return (proxy, method, arguments) -> {
            String operation = method.getName();
            if ("prepareStatement".equals(operation) && arguments[0] instanceof String) {
                String sql = (String) arguments[0];
                beforePrepare.run(actual, sql);
                Object result = jdbc.invoke(proxy, method, arguments);
                return observeStatement(result, sql);
            }
            switch (operation) {
                case "commit":
                    beforeCommit.run(actual);
                    break;
                case "close":
                    beforeClose.run(actual);
                    break;
                case "rollback":
                    beforeRollback.run(actual);
                    break;
                default:
                    break;
            }
            Object result = jdbc.invoke(proxy, method, arguments);
            if ("commit".equals(operation)) {
                afterCommit.run(actual);
            }
            return result;
        };
    }

    private Object observeStatement(Object actual, String sql) {
        boolean isFetch = sql.startsWith("FETCH FORWARD ");
        if (isFetch && !sql.startsWith("FETCH FORWARD 0 ")) {
            beforeFetch.run();
        }
        if (sql.startsWith("ANALYZE ")) {
            return utilityStatement(PreparedStatement.class.cast(actual));
        }
        if (sql.contains("\"__distance\"")) {
            return statement(PreparedStatement.class.cast(actual), sql);
        }
        if (isFetch) {
            return fetchStatement(PreparedStatement.class.cast(actual));
        }
        return actual;
    }

    private PreparedStatement statement(PreparedStatement actual, String sql) {
        List<Object> bound = new ArrayList<>();
        InvocationHandler jdbc = jdbcCalls(actual);
        return PreparedStatement.class.cast(
                Proxy.newProxyInstance(
                        PreparedStatement.class.getClassLoader(),
                        new Class<?>[] {PreparedStatement.class},
                        (proxy, method, arguments) -> {
                            if ("setObject".equals(method.getName())) {
                                int index = Integer.class.cast(arguments[0]);
                                while (bound.size() < index) {
                                    bound.add(null);
                                }
                                bound.set(index - 1, arguments[1]);
                            }
                            boolean isSearchExecution = "executeQuery".equals(method.getName())
                                    || (sql.startsWith("DECLARE ") && "executeUpdate".equals(method.getName()));
                            if (isSearchExecution) {
                                int cursorBody = sql.indexOf(" CURSOR FOR ");
                                command = sql.startsWith("DECLARE ") && cursorBody >= 0
                                        ? sql.substring(cursorBody + " CURSOR FOR ".length()) : sql;
                                values = new ArrayList<>(bound);
                            }
                            Object result = jdbc.invoke(proxy, method, arguments);
                            if (isSearchExecution
                                    && hasObservedSearch.compareAndSet(false, true)) {
                                afterFirstSearch.accept(actual.getConnection());
                            }
                            return result;
                        }));
    }

    private PreparedStatement utilityStatement(PreparedStatement actual) {
        InvocationHandler jdbc = jdbcCalls(actual);
        return PreparedStatement.class.cast(Proxy.newProxyInstance(
                PreparedStatement.class.getClassLoader(), new Class<?>[] {PreparedStatement.class},
                (proxy, method, arguments) -> {
                    if ("executeUpdate".equals(method.getName())) {
                        beforeUtilityExecute.run(actual.getConnection());
                    }
                    return jdbc.invoke(proxy, method, arguments);
                }));
    }

    private PreparedStatement fetchStatement(PreparedStatement actual) {
        InvocationHandler jdbc = jdbcCalls(actual);
        return PreparedStatement.class.cast(
                Proxy.newProxyInstance(
                        PreparedStatement.class.getClassLoader(),
                        new Class<?>[] {PreparedStatement.class},
                        (proxy, method, arguments) -> {
                            if ("executeQuery".equals(method.getName())) {
                                beforeExecuteFetch.run(actual.getConnection());
                            }
                            return jdbc.invoke(proxy, method, arguments);
                        }));
    }

    void beforeExecuteFetch(SqlAction action) {
        beforeExecuteFetch = action;
    }

    void beforeCommit(SqlAction action) {
        beforeCommit = action;
    }

    @FunctionalInterface
    interface SqlTextAction {
        /**
         * Observes a SQL command before preparation on the real connection.
         *
         * @param connection the real connection preparing the command
         * @param sql the command being prepared
         * @throws SQLException when the observation injects a JDBC failure
         */
        void run(Connection connection, String sql) throws SQLException;
    }

    void beforePrepare(SqlTextAction action) {
        beforePrepare = action;
    }

    void afterCommit(SqlAction action) {
        afterCommit = action;
    }

    void beforeClose(SqlAction action) {
        beforeClose = action;
    }

    void beforeRollback(SqlAction action) {
        beforeRollback = action;
    }

    void beforeUtilityExecute(SqlAction action) {
        beforeUtilityExecute = action;
    }

    void beforeFetch(Runnable action) {
        beforeFetch = action;
    }

    Connection latestConnection() {
        return observedConnection;
    }

    ConnectionProbe latestConnectionProbe() {
        return new ConnectionProbe(observedConnection);
    }

    /**
     * Observes identity and close state while the client owns the connection.
     */
    static final class ConnectionProbe {
        private final Connection connection;

        private ConnectionProbe(Connection connection) {
            this.connection = connection;
        }

        boolean observes(Connection candidate) {
            return connection == candidate;
        }

        boolean observesSameConnection(ConnectionProbe other) {
            return observes(other.connection);
        }

        boolean isClosed() throws SQLException {
            return connection.isClosed();
        }
    }

    String settingAfterCall(String name) throws SQLException {
        try {
            return setting(observedConnection, name);
        } finally {
            observedConnection.rollback();
        }
    }

    static String setting(Connection connection, String name) throws SQLException {
        try (PreparedStatement query =
                connection.prepareStatement("SELECT pg_catalog.current_setting(?)")) {
            query.setString(1, name);
            try (ResultSet rows = query.executeQuery()) {
                rows.next();
                return rows.getString(1);
            }
        }
    }

    private static InvocationHandler jdbcCalls(Object actual) {
        return (proxy, method, arguments) -> {
            try {
                return method.invoke(actual, arguments);
            } catch (InvocationTargetException failure) {
                throw failure.getCause();
            }
        };
    }

    String explain(Connection observer, boolean isForced) throws SQLException {
        if (command == null) {
            throw new SQLException("No actual SDK search was captured");
        }
        observer.setAutoCommit(false);
        try {
            if (isForced) {
                try (java.sql.Statement settings = observer.createStatement()) {
                    settings.execute("SET LOCAL enable_seqscan=off");
                }
            }
            try (PreparedStatement query = observer.prepareStatement("EXPLAIN " + command)) {
                for (int index = 0; index < values.size(); index++) {
                    query.setObject(index + 1, values.get(index));
                }
                StringBuilder plan = new StringBuilder();
                try (ResultSet rows = query.executeQuery()) {
                    while (rows.next()) {
                        plan.append(rows.getString(1)).append('\n');
                    }
                }
                ReportOutput.line("SDK search SQL: " + command);
                ReportOutput.line((isForced ? "Forced eligibility: " : "Natural plan: ") + plan);
                return plan.toString();
            }
        } finally {
            observer.rollback();
            observer.setAutoCommit(true);
        }
    }

    @Override
    public Connection getConnection(String user, String password) throws SQLException {
        throw new SQLFeatureNotSupportedException();
    }

    @Override
    public PrintWriter getLogWriter() {
        return writer;
    }

    @Override
    public void setLogWriter(PrintWriter value) {
        writer = value;
    }

    @Override
    public void setLoginTimeout(int seconds) {
        loginTimeout = seconds;
    }

    @Override
    public int getLoginTimeout() {
        return loginTimeout;
    }

    @Override
    public Logger getParentLogger() throws SQLFeatureNotSupportedException {
        throw new SQLFeatureNotSupportedException();
    }

    @Override
    public boolean isWrapperFor(Class<?> type) {
        return type.isInstance(this);
    }

    @Override
    public <T> T unwrap(Class<T> type) throws SQLException {
        if (type.isInstance(this)) {
            return type.cast(this);
        }
        throw new SQLException("Unsupported wrapper");
    }

    @FunctionalInterface
    interface SqlAction {
        /**
         * Performs an observation or actual SQL fault on the borrowed real connection.
         *
         * @param connection the real connection at this test boundary
         * @throws SQLException when the actual SQL operation fails
         */
        void run(Connection connection) throws SQLException;
    }
}
