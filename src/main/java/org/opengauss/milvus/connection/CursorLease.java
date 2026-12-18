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

import org.opengauss.core.BaseConnection;
import org.opengauss.milvus.OpenGaussMilvusException;

import java.sql.Connection;
import java.sql.SQLException;
import java.util.Collections;
import java.util.List;
import java.util.Properties;
import java.util.UUID;

/**
 * Owns one non-holdable SQL cursor and a lifetime deadline on an independently borrowed connection.
 *
 * @since 0.1.0
 */
public final class CursorLease implements AutoCloseable {
    private final BaseConnection connection;
    private final Properties trackingProperties;
    private final SqlContext sql;
    private final String name = "_og_mj_cursor_" + UUID.randomUUID().toString().replace("-", "");
    private boolean isClosed;
    private boolean hasRolledBack;

    CursorLease(BaseConnection owned, SqlContext initialized, Properties tracking) {
        connection = owned;
        sql = initialized;
        trackingProperties = tracking;
    }

    static void initialize(Connection connection, SqlContext sql, int timeoutSeconds, long deadline)
            throws SQLException {
        if (timeoutSeconds < 1 || !connection.getAutoCommit()) {
            throw new SQLException("Cursor requires a fresh connection and positive budget", "25001");
        }
        connection.setAutoCommit(false);
        connection.setReadOnly(true);
        if (deadline == 0L) {
            sql.beginDeadline();
        } else {
            sql.beginDeadline(deadline);
        }
        JdbcSession.configureEmptyStrings(connection, sql);
    }

    /**
     * Validates the storage and opens the cursor in the same transaction.
     * The owner remains responsible for release on failure.
     *
     * @param command the generated qualified SELECT
     * @param parameters the complete bound values
     * @param validate storage validation within the cursor transaction
     * @throws SQLException if validation or cursor declaration fails
     */
    public synchronized void declare(
            String command, List<?> parameters, JdbcSession.Work<Void> validate) throws SQLException {
        validate.run(sql);
        sql.update("DECLARE " + name + " NO SCROLL CURSOR FOR " + command, parameters);
        sql.query("FETCH FORWARD 0 FROM " + name, rows -> Boolean.TRUE);
        sql.checkDeadline();
    }

    /**
     * Fetches one bounded page without materializing the remaining result in Java.
     *
     * @param count the requested page size
     * @param decoder the page decoder
     * @param <T> the decoded page type
     * @return the decoded batch
     */
    public synchronized <T> T fetch(int count, SqlContext.Rows<T> decoder) {
        if (isClosed) {
            throw OpenGaussMilvusException.closed();
        }
        boolean isCompleted = false;
        try {
            T result =
                    sql.query(
                            "FETCH FORWARD " + count + " FROM " + name,
                            decoder,
                            Collections.emptyList());
            sql.checkDeadline();
            isCompleted = true;
            return result;
        } catch (SQLException | OpenGaussMilvusException | IllegalStateException | IllegalArgumentException failure) {
            isCompleted = true;
            throw afterFailure(failure);
        } finally {
            if (!isCompleted) {
                closeQuietly();
            }
        }
    }

    private void closeQuietly() {
        try {
            close();
        } catch (OpenGaussMilvusException | IllegalStateException | IllegalArgumentException ignored) {
            // Best-effort cleanup during abnormal non-SQL termination.
        }
    }

    private RuntimeException afterFailure(Exception failure) {
        try {
            close();
        } catch (OpenGaussMilvusException | IllegalStateException | IllegalArgumentException cleanup) {
            if (!hasRolledBack) {
                OpenGaussMilvusException error = diagnostic(failure, "unknown");
                error.addSuppressed(diagnostic(cleanup, "unknown"));
                return error;
            }
            failure.addSuppressed(diagnostic(cleanup, "rolled_back"));
        }
        return mapped(failure, hasRolledBack ? "rolled_back" : "unknown");
    }

    private static OpenGaussMilvusException diagnostic(Throwable failure, String outcome) {
        return JdbcDiagnostics.failure("JDBC cursor operation or cleanup failed", failure, outcome,
                OpenGaussMilvusException.STAGE_EXECUTE);
    }

    private static RuntimeException mapped(Exception failure, String outcome) {
        if (failure instanceof OpenGaussMilvusException && !"unknown".equals(outcome)) {
            return (OpenGaussMilvusException) failure;
        }
        return diagnostic(failure, outcome);
    }

    /**
     * Releases the cursor transaction and its borrowed connection exactly once.
     */
    @Override
    public synchronized void close() {
        if (isClosed) {
            return;
        }
        isClosed = true;
        Exception failure = null;
        try {
            if (!hasRolledBack && !connection.getAutoCommit()) {
                connection.rollback();
            }
            hasRolledBack = true;
        } catch (SQLException | OpenGaussMilvusException | IllegalStateException | IllegalArgumentException problem) {
            failure = problem;
        }
        try {
            JdbcSession.releaseNative(connection, trackingProperties);
        } catch (SQLException | OpenGaussMilvusException | IllegalStateException | IllegalArgumentException problem) {
            if (failure == null) {
                failure = problem;
            } else {
                failure.addSuppressed(
                        diagnostic(problem, hasRolledBack ? "rolled_back" : "unknown"));
            }
        } finally {
            sql.endDeadline();
        }
        if (failure != null) {
            String outcome = hasRolledBack ? "rolled_back" : "unknown";
            OpenGaussMilvusException error = diagnostic(failure, outcome);
            for (Throwable cleanup : failure.getSuppressed()) {
                error.addSuppressed(diagnostic(cleanup, outcome));
            }
            throw error;
        }
    }
}
