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

import io.milvus.v2.exception.ErrorCode;

import org.opengauss.milvus.OpenGaussMilvusException;

import java.io.EOFException;
import java.io.IOException;
import java.net.ConnectException;
import java.net.SocketException;
import java.net.SocketTimeoutException;
import java.nio.channels.ClosedChannelException;
import java.sql.SQLException;
import java.sql.SQLNonTransientConnectionException;
import java.sql.SQLRecoverableException;
import java.sql.SQLTimeoutException;
import java.sql.SQLTransientConnectionException;
import java.util.Locale;
import java.util.Optional;

/**
 * Creates public JDBC diagnostics without exposing driver exception contents, credentials, or row values.
 *
 * @since 0.1.0
 */
public final class JdbcDiagnostics {
    private static final int MAX_CAUSE_DEPTH = 8;

    private JdbcDiagnostics() {
    }

    /**
     * Creates a server error diagnostic with a sanitized cause in the execute stage.
     *
     * @param message the public summary
     * @param cause the underlying failure, if available
     * @param outcome the public commit outcome
     * @return the public JDBC diagnostic
     */
    public static OpenGaussMilvusException failure(String message, Throwable cause, String outcome) {
        return failure(ErrorCode.SERVER_ERROR, message, cause, outcome, OpenGaussMilvusException.STAGE_EXECUTE);
    }

    /**
     * Creates a server error diagnostic with a sanitized cause in an explicit lifecycle stage.
     *
     * @param message the public summary
     * @param cause the underlying failure, if available
     * @param outcome the public commit outcome
     * @param stage the lifecycle stage where the failure occurred
     * @return the public JDBC diagnostic
     */
    public static OpenGaussMilvusException failure(
            String message, Throwable cause, String outcome, String stage) {
        return failure(ErrorCode.SERVER_ERROR, message, cause, outcome, stage);
    }

    /**
     * Supports driver authentication and connection errors with their public SDK error category.
     *
     * @param category the public SDK error category
     * @param message the public summary
     * @param cause the underlying failure, if available
     * @param outcome the public commit outcome
     * @return the public JDBC diagnostic
     */
    public static OpenGaussMilvusException failure(
            ErrorCode category, String message, Throwable cause, String outcome) {
        return failure(category, message, cause, outcome, OpenGaussMilvusException.STAGE_EXECUTE);
    }

    /**
     * Classifies and wraps a JDBC or transport failure into a sanitized exception.
     *
     * @param category the public SDK error category
     * @param message the public sanitized summary
     * @param cause the underlying failure, if available
     * @param outcome the public commit outcome
     * @param stage the lifecycle stage where the failure occurred
     * @return the classified sanitized diagnostic
     */
    public static OpenGaussMilvusException failure(
            ErrorCode category, String message, Throwable cause, String outcome, String stage) {
        return buildClassified(new DiagnosticScope(category, null, outcome, stage), message, cause);
    }

    /**
     * Classifies a server failure while allowing a fallback SQLSTATE (for example from rollback cleanup).
     *
     * @param message the public sanitized summary
     * @param cause the underlying failure, if available
     * @param fallbackSqlState optional fallback SQLSTATE when absent on the primary cause
     * @param outcome the public commit outcome
     * @param stage the lifecycle stage where the failure occurred
     * @return the classified sanitized diagnostic
     */
    public static OpenGaussMilvusException classify(
            String message, Throwable cause, String fallbackSqlState, String outcome, String stage) {
        return buildClassified(
                new DiagnosticScope(ErrorCode.SERVER_ERROR, fallbackSqlState, outcome, stage), message, cause);
    }

    private static OpenGaussMilvusException buildClassified(
            DiagnosticScope scope, String message, Throwable cause) {
        String effectiveStage = scope.stage == null || scope.stage.isEmpty()
                ? OpenGaussMilvusException.STAGE_EXECUTE
                : scope.stage;
        Signals signals = inspect(cause, scope.fallbackSqlState);
        Classification classified = classifySignals(signals, scope.outcome, effectiveStage);
        OpenGaussMilvusException result = OpenGaussMilvusException.builder(scope.category, message)
                .sqlState(signals.sqlState())
                .commitOutcome(scope.outcome)
                .stage(effectiveStage)
                .connectionLost(classified.isConnectionLost)
                .timedOut(classified.isTimedOut)
                .diagnostic(classified.diagnostic)
                .build();
        return withCause(result, cause);
    }

    /**
     * Merges a secondary close or cleanup failure onto an existing primary diagnostic.
     *
     * @param primary the first captured failure, or null
     * @param secondary the additional failure, or null
     * @return the primary failure with any distinct secondary attached as suppressed
     */
    public static OpenGaussMilvusException merge(
            OpenGaussMilvusException primary, OpenGaussMilvusException secondary) {
        if (secondary == null) {
            return primary;
        }
        if (primary == null) {
            return secondary;
        }
        if (primary != secondary) {
            primary.addSuppressed(secondary);
        }
        return primary;
    }

    private static Classification classifySignals(Signals signals, String outcome, String stage) {
        String sqlState = signals.sqlState();
        String lower = signals.lowerText();
        boolean isConnectStage = OpenGaussMilvusException.STAGE_CONNECT.equals(stage);
        boolean isAuth = (sqlState != null && sqlState.startsWith("28"))
                || (isConnectStage && sqlState == null && matchesAuthMessage(lower));
        if (isAuth) {
            return new Classification(false, false, formatDiagnostic("openGauss authentication failed", sqlState, ""));
        }
        boolean isRefused = signals.isConnectException
                || ((sqlState == null || "08001".equals(sqlState)) && lower.contains("connection refused"));
        boolean isTimedOut = signals.isTimeout();
        boolean isCanceled = !isTimedOut && ("57014".equals(sqlState) || "HY008".equals(sqlState));
        if (isConnectStage) {
            return classifyConnect(sqlState, isTimedOut, isRefused, isCanceled);
        }
        if (isRefused) {
            return new Classification(false, false, formatDiagnostic("openGauss connection refused", sqlState, ""));
        }
        return classifyExecution(signals, outcome, stage, isTimedOut, isCanceled);
    }

    private static Classification classifyConnect(
            String sqlState, boolean isTimedOut, boolean isRefused, boolean isCanceled) {
        if (isTimedOut) {
            return new Classification(false, true, formatDiagnostic("openGauss connection timed out", sqlState, ""));
        } else if (isRefused) {
            return new Classification(false, false, formatDiagnostic("openGauss connection refused", sqlState, ""));
        } else if (isCanceled) {
            return new Classification(false, false, formatDiagnostic("openGauss connection canceled", sqlState, ""));
        } else {
            return new Classification(false, false, formatDiagnostic("openGauss connection failed", sqlState, ""));
        }
    }

    private static Classification classifyExecution(
            Signals signals, String outcome, String stage, boolean isTimedOut, boolean isCanceled) {
        String sqlState = signals.sqlState();
        String lower = signals.lowerText();
        String suffix = unknownOutcomeSuffix(outcome, stage);
        if ("55P03".equals(sqlState)) {
            boolean isLockTimeout = isTimedOut || matchesLockTimeoutMessage(lower);
            return new Classification(false, isLockTimeout,
                    formatDiagnostic("openGauss lock unavailable", sqlState, suffix));
        }
        boolean isServerDisconnect = isServerDisconnectState(sqlState) || signals.isSqlConnectionException;
        if (isTimedOut) {
            String prefix = OpenGaussMilvusException.STAGE_ANALYZE.equals(stage)
                    ? "openGauss analyze timed out"
                    : "openGauss execution timed out";
            return new Classification(isServerDisconnect, true, formatDiagnostic(prefix, sqlState, suffix));
        }
        if (isCanceled) {
            return new Classification(false, false, formatDiagnostic("openGauss query canceled", sqlState, suffix));
        }
        boolean isTransportDrop = signals.isTransportDisconnect
                || (sqlState == null && matchesDisconnectMessage(lower));
        if (isServerDisconnect || isTransportDrop) {
            return new Classification(true, false,
                    formatDiagnostic(connectionLostPrefix(stage), sqlState, suffix));
        }
        return classifySqlStateFallback(sqlState, suffix);
    }

    private static Classification classifySqlStateFallback(String sqlState, String suffix) {
        if ("23505".equals(sqlState) || "2BP01".equals(sqlState)) {
            return new Classification(false, false, formatDiagnostic("openGauss object conflict", sqlState, suffix));
        } else if ("42501".equals(sqlState)) {
            return new Classification(false, false, formatDiagnostic("openGauss permission denied", sqlState, suffix));
        } else if ("25006".equals(sqlState)) {
            return new Classification(false, false,
                    formatDiagnostic("openGauss read-only transaction rejected write", sqlState, suffix));
        } else {
            return new Classification(false, false, formatDiagnostic("openGauss database error", sqlState, suffix));
        }
    }

    private static boolean isServerDisconnectState(String sqlState) {
        return (sqlState != null && sqlState.startsWith("08"))
                || "57P01".equals(sqlState)
                || "57P02".equals(sqlState)
                || "57P03".equals(sqlState);
    }

    static boolean isConnectionFailure(Throwable failure) {
        if (!(failure instanceof SQLException)) {
            return false;
        }
        return isServerDisconnectState(((SQLException) failure).getSQLState())
                || failure instanceof SQLRecoverableException
                || failure instanceof SQLTransientConnectionException
                || failure instanceof SQLNonTransientConnectionException;
    }

    static OpenGaussMilvusException withCause(OpenGaussMilvusException diagnostic, Throwable cause) {
        if (cause != null) {
            diagnostic.initCause(safeCause(cause, 0));
        }
        return diagnostic;
    }

    static boolean isTimeout(Throwable failure) {
        return inspect(failure, null).isTimeout();
    }

    private static Signals inspect(Throwable root, String fallbackSqlState) {
        Signals signals = new Signals(validState(fallbackSqlState).orElse(null));
        Throwable current = root;
        for (int depth = 0; current != null && depth < MAX_CAUSE_DEPTH; depth++) {
            signals.accept(current);
            Throwable next = current.getCause();
            if (next == current) {
                break;
            }
            current = next;
        }
        return signals;
    }

    private static String connectionLostPrefix(String stage) {
        if (OpenGaussMilvusException.STAGE_COMMIT.equals(stage)) {
            return "openGauss connection lost during commit";
        }
        if (OpenGaussMilvusException.STAGE_ANALYZE.equals(stage)) {
            return "openGauss connection lost during analyze";
        }
        return "openGauss connection lost during execution";
    }

    private static String unknownOutcomeSuffix(String outcome, String stage) {
        if (!"unknown".equals(outcome)) {
            return "";
        }
        if (OpenGaussMilvusException.STAGE_ANALYZE.equals(stage)) {
            return "; analyze outcome may be unknown";
        }
        return "; commit outcome may be unknown";
    }

    private static String formatDiagnostic(String prefix, String sqlState, String suffix) {
        String text = prefix + suffix;
        if (sqlState != null) {
            return text + " (SQLSTATE " + sqlState + ")";
        }
        return text;
    }

    private static boolean matchesAuthMessage(String lower) {
        return lower.contains("invalid username/password")
                || lower.contains("password authentication failed")
                || lower.contains("authentication failed")
                || lower.contains("login denied")
                || lower.contains("invalid authorization");
    }

    private static boolean matchesTimeoutMessage(String lower) {
        return lower.contains("timed out")
                || lower.contains("statement timeout")
                || lower.contains("timeout expired")
                || lower.contains("timeout while")
                || lower.contains("deadline expired");
    }

    private static boolean matchesLockTimeoutMessage(String lower) {
        return lower.contains("timeout")
                || lower.contains("timed out")
                || lower.contains("lock wait");
    }

    private static boolean matchesDisconnectMessage(String lower) {
        return lower.contains("connection reset")
                || lower.contains("broken pipe")
                || lower.contains("socket closed")
                || lower.contains("connection closed")
                || lower.contains("unexpected eof")
                || lower.contains("terminating connection")
                || lower.contains("i/o error");
    }

    private static Optional<String> validState(String candidate) {
        return candidate != null && candidate.matches("[A-Z0-9]{5}")
                ? Optional.of(candidate)
                : Optional.empty();
    }

    private static Throwable safeCause(Throwable failure, int depth) {
        Throwable copy;
        if (failure instanceof SQLTimeoutException) {
            copy = new SQLTimeoutException("JDBC statement timed out", state((SQLException) failure).orElse(null));
        } else if (failure instanceof SQLException) {
            copy = new SQLException("JDBC operation failed", state((SQLException) failure).orElse(null));
        } else if (failure instanceof SocketTimeoutException) {
            copy = new SocketTimeoutException("JDBC transport timed out");
        } else if (failure instanceof ConnectException) {
            copy = new ConnectException("JDBC connection refused");
        } else if (failure instanceof EOFException) {
            copy = new EOFException("JDBC transport closed before a response");
        } else if (failure instanceof IOException) {
            copy = new IOException("JDBC transport failed");
        } else {
            copy = new Exception("JDBC operation did not complete");
        }
        Throwable next = failure.getCause();
        if (next != null && next != failure && depth < 7) {
            copy.initCause(safeCause(next, depth + 1));
        }
        return copy;
    }

    private static Optional<String> state(SQLException failure) {
        return validState(failure.getSQLState());
    }

    private static final class DiagnosticScope {
        private final ErrorCode category;
        private final String fallbackSqlState;
        private final String outcome;
        private final String stage;

        private DiagnosticScope(ErrorCode category, String fallbackSqlState, String outcome, String stage) {
            this.category = category;
            this.fallbackSqlState = fallbackSqlState;
            this.outcome = outcome;
            this.stage = stage;
        }
    }

    private static final class Classification {
        private final boolean isConnectionLost;
        private final boolean isTimedOut;
        private final String diagnostic;

        private Classification(boolean isConnectionLost, boolean isTimedOut, String diagnostic) {
            this.isConnectionLost = isConnectionLost;
            this.isTimedOut = isTimedOut;
            this.diagnostic = diagnostic;
        }
    }

    private static final class Signals {
        private final String fallbackSqlState;
        private final StringBuilder lowerBuffer = new StringBuilder();
        private String foundState;
        private boolean isExplicitTimeout;
        private boolean isConnectException;
        private boolean isSqlConnectionException;
        private boolean isTransportDisconnect;

        private Signals(String fallbackSqlState) {
            this.fallbackSqlState = fallbackSqlState;
        }

        private String sqlState() {
            return foundState != null ? foundState : fallbackSqlState;
        }

        private String lowerText() {
            return lowerBuffer.toString();
        }

        private boolean isTimeout() {
            String sqlState = sqlState();
            return isExplicitTimeout
                    || "HYT00".equals(sqlState)
                    || ((sqlState == null || sqlState.startsWith("08") || "57014".equals(sqlState))
                            && matchesTimeoutMessage(lowerText()));
        }

        private void accept(Throwable current) {
            classifyCauseType(current);
            if (current.getMessage() != null) {
                lowerBuffer.append(' ').append(current.getMessage().toLowerCase(Locale.ROOT));
            }
        }

        private void classifyCauseType(Throwable current) {
            if (current instanceof SQLException) {
                acceptSqlException((SQLException) current);
                return;
            }
            if (current instanceof OpenGaussMilvusException) {
                acceptMilvusException((OpenGaussMilvusException) current);
                return;
            }
            if (current instanceof SocketTimeoutException) {
                isExplicitTimeout = true;
                return;
            }
            if (current instanceof ConnectException) {
                isConnectException = true;
                return;
            }
            if (current instanceof EOFException
                    || current instanceof SocketException
                    || current instanceof ClosedChannelException) {
                isTransportDisconnect = true;
            }
        }

        private void acceptSqlException(SQLException failure) {
            if (foundState == null) {
                foundState = validState(failure.getSQLState()).orElse(null);
            }
            if (failure instanceof SQLTimeoutException) {
                isExplicitTimeout = true;
            }
            if (failure instanceof SQLRecoverableException
                    || failure instanceof SQLTransientConnectionException
                    || failure instanceof SQLNonTransientConnectionException) {
                isSqlConnectionException = true;
            }
        }

        private void acceptMilvusException(OpenGaussMilvusException existing) {
            if (foundState == null) {
                foundState = validState(existing.getSqlState()).orElse(null);
            }
            if (existing.isTimedOut()) {
                isExplicitTimeout = true;
            }
            if (existing.isConnectionLost()) {
                isSqlConnectionException = true;
            }
        }
    }
}
