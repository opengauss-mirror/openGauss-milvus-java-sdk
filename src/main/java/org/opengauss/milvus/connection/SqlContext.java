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

package org.opengauss.milvus.connection;

import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.util.Collections;
import java.util.List;

/**
 * Transaction-scoped SQL access; statements and result sets never escape their callbacks.
 *
 * @since 0.1.0
 */
public final class SqlContext {
    private final Connection connection;
    private final int queryTimeoutSeconds;
    private boolean hasDeadline;
    private boolean isMillisecondTimeoutRequired;
    private long deadlineNanos;
    private long baselineTimeoutMillis;

    SqlContext(Connection connection, int timeout) {
        this.connection = connection;
        this.queryTimeoutSeconds = timeout;
    }

    /**
     * Builds or consumes the connection boundary contract.
     *
     * @since 0.1.0
     */
    @FunctionalInterface
    public interface Rows<T> {
        /**
         * Converts the current JDBC result while it is open.
         *
         * @param result the query result to return
         * @return the decoded value of this result set
         * @throws SQLException if the underlying operation cannot complete
         */
        T read(ResultSet result) throws SQLException;
    }

    void beginDeadline() throws SQLException {
        beginDeadline(System.nanoTime() + java.util.concurrent.TimeUnit.SECONDS.toNanos(queryTimeoutSeconds));
    }

    void beginOrdinaryDeadline(long requestDeadline) throws SQLException {
        deadlineNanos = requestDeadline;
        hasDeadline = true;
        checkDeadline();
    }

    void beginDeadline(long requestDeadline) throws SQLException {
        beginOrdinaryDeadline(requestDeadline);
        isMillisecondTimeoutRequired = true;
        hasDeadline = true;
        try (PreparedStatement statement =
                connection.prepareStatement(
                        "SELECT setting::bigint,unit FROM pg_catalog.pg_settings WHERE"
                                + " name='statement_timeout'")) {
            configureTimeout(statement);
            try (ResultSet rows = statement.executeQuery()) {
                if (!rows.next() || !"ms".equals(rows.getString(2))) {
                    throw new SQLException(
                            "Database statement timeout must expose millisecond units", "0A000");
                }
                baselineTimeoutMillis = rows.getLong(1);
            }
        }
        checkDeadline();
    }

    void endDeadline() {
        hasDeadline = false;
        isMillisecondTimeoutRequired = false;
        baselineTimeoutMillis = 0;
        deadlineNanos = 0;
    }

    boolean isBounded() {
        return isMillisecondTimeoutRequired;
    }

    /**
     * Checks the same request deadline during bounded Java result processing.
     *
     * @throws SQLException when the enclosing request budget has expired
     */
    public void checkBudget() throws SQLException {
        checkDeadline();
    }

    void checkDeadline() throws SQLException {
        if (hasDeadline && deadlineNanos - System.nanoTime() <= 0) {
            throw new java.sql.SQLTimeoutException("Request execution deadline expired", "HYT00");
        }
    }

    /**
     * Returns the remaining bounded query budget, including any shorter server baseline.
     *
     * @return the remaining budget in milliseconds
     * @throws SQLException if the request deadline has expired
     */
    public int remainingMillis() throws SQLException {
        checkDeadline();
        long remaining =
                Math.max(
                        1L,
                        java.util.concurrent.TimeUnit.NANOSECONDS.toMillis(
                                deadlineNanos - System.nanoTime()));
        if (baselineTimeoutMillis > 0) {
            remaining = Math.min(remaining, baselineTimeoutMillis);
        }
        return (int) Math.min(remaining, Integer.MAX_VALUE);
    }

    private void configureTimeout(PreparedStatement statement) throws SQLException {
        if (!hasDeadline) {
            statement.setQueryTimeout(queryTimeoutSeconds);
            return;
        }
        int remaining = remainingMillis();
        if (statement.isWrapperFor(org.opengauss.jdbc.PgStatement.class)) {
            statement.unwrap(org.opengauss.jdbc.PgStatement.class).setQueryTimeoutMs(remaining);
        } else if (!isMillisecondTimeoutRequired) {
            // Standard JDBC exposes whole seconds. Commit still checks the exact deadline.
            statement.setQueryTimeout((int) ((remaining + 999L) / 1000L));
        } else {
            throw new java.sql.SQLFeatureNotSupportedException(
                    "Bounded execution requires the openGauss driver's millisecond statement timeout",
                    "0A000");
        }
    }

    PreparedStatement prepare(String sql, List<?> parameters) throws SQLException {
        PreparedStatement statement = connection.prepareStatement(sql);
        try {
            configureTimeout(statement);
            for (int index = 0; index < parameters.size(); index++) {
                statement.setObject(index + 1, parameters.get(index));
            }
            return statement;
        } catch (SQLException | RuntimeException | Error failure) {
            try {
                statement.close();
            } catch (SQLException | RuntimeException cleanup) {
                failure.addSuppressed(JdbcDiagnostics.failure(
                        "JDBC statement could not be released", cleanup, "not_started"));
            }
            throw failure;
        }
    }

    /**
     * Executes a statement without bound values.
     *
     * @param sql the bound SQL executor for the current transaction
     * @return the JDBC affected-row count
     * @throws SQLException if the underlying operation cannot complete
     */
    public int update(String sql) throws SQLException {
        return update(sql, Collections.emptyList());
    }

    /**
     * Reads a result without bound values.
     *
     * @param <T> the decoded result type
     * @param sql the bound SQL executor for the current transaction
     * @param reader the current result-set decoder
     * @return the official query response
     * @throws SQLException if the underlying operation cannot complete
     */
    public <T> T query(String sql, Rows<T> reader) throws SQLException {
        return query(sql, reader, Collections.emptyList());
    }

    /**
     * Executes bound SQL and returns its affected-row count.
     *
     * @param sql the bound SQL executor for the current transaction
     * @param parameters bound values in SQL placeholder order
     * @return the JDBC affected-row count
     * @throws SQLException if the underlying operation cannot complete
     */
    public int update(String sql, List<?> parameters) throws SQLException {
        try (PreparedStatement statement = prepare(sql, parameters)) {
            return statement.executeUpdate();
        }
    }

    /**
     * Reads bound SQL before closing its result set.
     *
     * @param <T> the decoded result type
     * @param sql the bound SQL executor for the current transaction
     * @param reader the current result-set decoder
     * @param parameters bound values in SQL placeholder order
     * @return the official query response
     * @throws SQLException if the underlying operation cannot complete
     */
    public <T> T query(String sql, Rows<T> reader, List<?> parameters) throws SQLException {
        try (PreparedStatement statement = prepare(sql, parameters)) {
            try (ResultSet result = statement.executeQuery()) {
                return reader.read(result);
            }
        }
    }

    /**
     * Visits a generated SELECT in bounded wire batches, with a fresh deadline check per FETCH.
     * On failure the transaction owner rolls back the non-holdable cursor automatically.
     *
     * @param command the generated SELECT
     * @param parameters the bound values in placeholder order
     * @param pageSize the number of rows fetched at a time
     * @param decoder decodes a page and returns the number of rows consumed
     * @throws SQLException if the cursor cannot be scanned
     */
    public void scan(String command, List<?> parameters, int pageSize, Rows<Integer> decoder)
            throws SQLException {
        String cursor = "_og_mj_snapshot_" + java.util.UUID.randomUUID().toString().replace("-", "");
        update("DECLARE " + cursor + " NO SCROLL CURSOR FOR " + command, parameters);
        while (query("FETCH FORWARD " + pageSize + " FROM " + cursor, decoder) == pageSize) {
            checkDeadline();
        }
        update("CLOSE " + cursor);
    }

    /**
     * Checks the driver protocol and TEMP privilege before the writer decides its transport.
     *
     * @return whether the connection can use COPY with temporary storage
     * @throws SQLException if the capability or privilege check fails
     */
    public boolean supportsCopy() throws SQLException {
        return connection.isWrapperFor(org.opengauss.PGConnection.class)
                && query("SELECT pg_catalog.has_database_privilege(current_database(), 'TEMP')",
                        rows -> rows.next() && rows.getBoolean(1));
    }

    /**
     * Sends an already prepared COPY frame over the owning transaction connection.
     *
     * @param command the generated COPY command
     * @param input the stream containing the COPY frame
     * @param bufferBytes the driver copy buffer size in bytes
     * @return the number of rows reported by COPY
     * @throws SQLException if the database rejects COPY or timeout setup
     * @throws java.io.IOException if reading the COPY stream fails
     */
    public long copyIn(String command, java.io.InputStream input, int bufferBytes)
            throws SQLException, java.io.IOException {
        long baseline = query(
                "SELECT setting::bigint,unit FROM pg_catalog.pg_settings WHERE name='statement_timeout'",
                rows -> {
                    if (!rows.next() || !"ms".equals(rows.getString(2))) {
                        throw new SQLException("Database statement timeout must expose milliseconds", "0A000");
                    }
                    return rows.getLong(1);
                });
        long limit = hasDeadline ? remainingMillis()
                : Math.min(Integer.MAX_VALUE, queryTimeoutSeconds * 1000L);
        setCopyTimeout(baseline == 0 ? limit : Math.min(baseline, limit));
        long rows = connection.unwrap(org.opengauss.PGConnection.class).getCopyAPI()
                .copyIn(command, input, bufferBytes);
        // On failure the owning transaction rolls this local setting back with the COPY.
        setCopyTimeout(baseline);
        return rows;
    }

    private void setCopyTimeout(long millis) throws SQLException {
        query("SELECT pg_catalog.set_config('statement_timeout',?,true)", rows -> Boolean.TRUE,
                Collections.singletonList(millis + "ms"));
    }
}
