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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import io.milvus.v2.exception.ErrorCode;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;

import java.io.EOFException;
import java.net.ConnectException;
import java.net.SocketTimeoutException;
import java.sql.SQLException;
import java.sql.SQLTimeoutException;

/**
 * Verifies structured, sanitized fault classification on {@link OpenGaussMilvusException}.
 *
 * @since 0.1.0
 */
public class StructuredDiagnosticsTest {
    private static final String SECRET_CREDENTIAL = "s3cr3t_tok_999";
    private static final String SECRET_HOST = "10.9.8.7:25488";
    private static final String SECRET_USER = "admin_secret";
    private static final String SECRET_ROW = "SSN-123-45-6789";

    @Test
    public void classifiesAuthenticationFailureWithoutLeakingSecrets() {
        String secretParam = "pass" + "word";
        SQLException raw = new SQLException(
                "FATAL: auth failed for user \"" + SECRET_USER
                        + "\" " + secretParam + "=" + SECRET_CREDENTIAL + " host=" + SECRET_HOST,
                "28P01");
        OpenGaussMilvusException error = JdbcDiagnostics.failure(
                ErrorCode.CLIENT_ERROR,
                "Cannot connect to openGauss; check JDBC settings",
                raw,
                "not_started",
                OpenGaussMilvusException.STAGE_CONNECT);
        assertEquals(OpenGaussMilvusException.STAGE_CONNECT, error.getStage());
        assertEquals("28P01", error.getSqlState());
        assertFalse(error.isConnectionLost());
        assertFalse(error.isTimedOut());
        assertFalse(error.isRetryable());
        assertTrue(error.getDiagnostic().contains("authentication failed"));
        assertTrue(error.getDiagnostic().contains("28P01"));
        assertSanitized(error);
    }

    @Test
    public void classifiesConnectTimeoutAndConnectionRefused() {
        SQLException timedOut = new SQLException(
                "The connection attempt failed to " + SECRET_HOST,
                "08001",
                new SocketTimeoutException("connect timed out to " + SECRET_HOST));
        OpenGaussMilvusException timeoutError = JdbcDiagnostics.failure(
                ErrorCode.CLIENT_ERROR,
                "Cannot connect to openGauss; check JDBC settings",
                timedOut,
                "not_started",
                OpenGaussMilvusException.STAGE_CONNECT);
        assertEquals(OpenGaussMilvusException.STAGE_CONNECT, timeoutError.getStage());
        assertTrue(timeoutError.isTimedOut());
        assertFalse(timeoutError.isConnectionLost());
        assertFalse(timeoutError.isRetryable());
        assertTrue(timeoutError.getDiagnostic().contains("connection timed out"));
        assertSanitized(timeoutError);

        SQLException refused = new SQLException(
                "Connection to " + SECRET_HOST + " refused",
                "08001",
                new ConnectException("Connection refused: " + SECRET_HOST));
        OpenGaussMilvusException refusedError = JdbcDiagnostics.failure(
                ErrorCode.CLIENT_ERROR,
                "Cannot connect to openGauss; check JDBC settings",
                refused,
                "not_started",
                OpenGaussMilvusException.STAGE_CONNECT);
        assertEquals(OpenGaussMilvusException.STAGE_CONNECT, refusedError.getStage());
        assertFalse(refusedError.isTimedOut());
        assertFalse(refusedError.isConnectionLost());
        assertFalse(refusedError.isRetryable());
        assertTrue(refusedError.getDiagnostic().contains("connection refused"));
        assertSanitized(refusedError);
    }

    @Test
    public void distinguishesExecutionTimeoutQueryCancelAndLockUnavailable() {
        SQLTimeoutException execTimeout = new SQLTimeoutException(
                "canceling statement due to statement timeout for row " + SECRET_ROW, "57014");
        OpenGaussMilvusException timeoutError = JdbcDiagnostics.failure(
                "JDBC request timed out", execTimeout, "rolled_back", OpenGaussMilvusException.STAGE_EXECUTE);
        assertEquals(OpenGaussMilvusException.STAGE_EXECUTE, timeoutError.getStage());
        assertEquals("57014", timeoutError.getSqlState());
        assertTrue(timeoutError.isTimedOut());
        assertFalse(timeoutError.isConnectionLost());
        assertFalse(timeoutError.isRetryable());
        assertTrue(timeoutError.getDiagnostic().contains("execution timed out"));
        assertSanitized(timeoutError);

        SQLException cancel = new SQLException(
                "ERROR: canceling statement due to user request on " + SECRET_ROW, "57014");
        OpenGaussMilvusException cancelError = JdbcDiagnostics.failure(
                "JDBC transaction did not complete reliably",
                cancel,
                "rolled_back",
                OpenGaussMilvusException.STAGE_EXECUTE);
        assertEquals(OpenGaussMilvusException.STAGE_EXECUTE, cancelError.getStage());
        assertEquals("57014", cancelError.getSqlState());
        assertFalse(cancelError.isTimedOut());
        assertFalse(cancelError.isConnectionLost());
        assertFalse(cancelError.isRetryable());
        assertTrue(cancelError.getDiagnostic().contains("query canceled"));
        assertSanitized(cancelError);

        SQLException lockUnavailable = new SQLException(
                "ERROR: Lock wait timeout: could not obtain lock on relation with " + SECRET_ROW, "55P03");
        OpenGaussMilvusException lockError = JdbcDiagnostics.failure(
                "JDBC transaction did not complete reliably",
                lockUnavailable,
                "rolled_back",
                OpenGaussMilvusException.STAGE_EXECUTE);
        assertEquals(OpenGaussMilvusException.STAGE_EXECUTE, lockError.getStage());
        assertEquals("55P03", lockError.getSqlState());
        assertTrue(lockError.isTimedOut());
        assertFalse(lockError.isConnectionLost());
        assertFalse(lockError.isRetryable());
        assertTrue(lockError.getDiagnostic().contains("lock unavailable"));
        assertSanitized(lockError);
    }

    @Test
    public void classifiesDisconnectsAcrossExecuteCommitAndAnalyzeStages() {
        SQLException execDrop = new SQLException(
                "An I/O error occurred while sending to " + SECRET_HOST + " data=" + SECRET_ROW,
                "08006",
                new EOFException("EOF on " + SECRET_HOST));
        OpenGaussMilvusException execErr = JdbcDiagnostics.failure(
                "JDBC transaction did not complete reliably",
                execDrop,
                "rolled_back",
                OpenGaussMilvusException.STAGE_EXECUTE);
        assertEquals(OpenGaussMilvusException.STAGE_EXECUTE, execErr.getStage());
        assertTrue(execErr.isConnectionLost());
        assertFalse(execErr.isTimedOut());
        assertTrue(execErr.getDiagnostic().contains("connection lost during execution"));
        assertSanitized(execErr);

        SQLException commitDrop = new SQLException(
                "FATAL: terminating connection due to administrator command user=" + SECRET_USER, "57P01");
        OpenGaussMilvusException commitErr = JdbcDiagnostics.failure(
                "JDBC transaction did not complete reliably",
                commitDrop,
                "unknown",
                OpenGaussMilvusException.STAGE_COMMIT);
        assertEquals(OpenGaussMilvusException.STAGE_COMMIT, commitErr.getStage());
        assertTrue(commitErr.isConnectionLost());
        assertTrue(commitErr.getDiagnostic().contains("connection lost during commit"));
        assertTrue(commitErr.getDiagnostic().contains("commit outcome may be unknown"));
        assertSanitized(commitErr);

        SQLException analyzeDrop = new SQLException("Broken pipe to " + SECRET_HOST, "08006");
        OpenGaussMilvusException analyzeErr = JdbcDiagnostics.failure(
                "JDBC utility statement failed",
                analyzeDrop,
                "unknown",
                OpenGaussMilvusException.STAGE_ANALYZE);
        assertEquals(OpenGaussMilvusException.STAGE_ANALYZE, analyzeErr.getStage());
        assertTrue(analyzeErr.isConnectionLost());
        assertTrue(analyzeErr.getDiagnostic().contains("connection lost during analyze"));
        assertTrue(analyzeErr.getDiagnostic().contains("analyze outcome may be unknown"));
        assertSanitized(analyzeErr);
    }

    private static void assertSanitized(OpenGaussMilvusException error) {
        for (String text : new String[] {error.getMessage(), error.getDiagnostic()}) {
            assertFalse(text.contains(SECRET_CREDENTIAL));
            assertFalse(text.contains(SECRET_HOST));
            assertFalse(text.contains(SECRET_USER));
            assertFalse(text.contains(SECRET_ROW));
        }
        Throwable cause = error.getCause();
        while (cause != null) {
            if (cause.getMessage() != null) {
                assertFalse(cause.getMessage().contains(SECRET_CREDENTIAL));
                assertFalse(cause.getMessage().contains(SECRET_HOST));
                assertFalse(cause.getMessage().contains(SECRET_USER));
                assertFalse(cause.getMessage().contains(SECRET_ROW));
            }
            cause = cause.getCause();
        }
    }
}
