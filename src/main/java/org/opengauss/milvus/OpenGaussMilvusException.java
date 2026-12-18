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

import io.milvus.v2.exception.ErrorCode;
import io.milvus.v2.exception.MilvusClientException;

/**
 * A redacted JDBC failure with an explicit transaction outcome. Requests are never replayed.
 *
 * @since 0.1.0
 */
public final class OpenGaussMilvusException extends MilvusClientException {
    /** Lifecycle stage for client-side validation or closed-client errors. */
    public static final String STAGE_CLIENT = "client";

    /** Lifecycle stage for connection establishment and initialization. */
    public static final String STAGE_CONNECT = "connect";

    /** Lifecycle stage for SQL statement execution and result decoding. */
    public static final String STAGE_EXECUTE = "execute";

    /** Lifecycle stage for transaction commit confirmation. */
    public static final String STAGE_COMMIT = "commit";

    /** Lifecycle stage for standalone ANALYZE execution. */
    public static final String STAGE_ANALYZE = "analyze";

    private static final long serialVersionUID = 1L;

    private final String sqlState;
    private final String commitOutcome;
    private final String stage;
    private final boolean isConnectionLost;
    private final boolean isTimedOut;
    private final String diagnostic;

    /**
     * Creates a redacted exception with default client-stage metadata.
     *
     * @param code the official error category
     * @param message the non-secret operation description
     * @param sqlState the optional SQLSTATE to retain safely
     * @param outcome the known transaction commit outcome
     */
    public OpenGaussMilvusException(
            ErrorCode code, String message, String sqlState, String outcome) {
        this(builder(code, message)
                .sqlState(sqlState)
                .commitOutcome(outcome)
                .stage(STAGE_CLIENT)
                .timedOut("HYT00".equals(sqlState))
                .diagnostic(message));
    }

    private OpenGaussMilvusException(Builder builder) {
        super(builder.code, builder.message);
        this.sqlState = builder.sqlState != null && builder.sqlState.matches("[A-Z0-9]{5}")
                ? builder.sqlState
                : null;
        this.commitOutcome = builder.commitOutcome;
        this.stage = builder.stage == null || builder.stage.isEmpty() ? STAGE_CLIENT : builder.stage;
        this.isConnectionLost = builder.isConnectionLost;
        this.isTimedOut = builder.isTimedOut;
        this.diagnostic = builder.diagnostic == null || builder.diagnostic.isEmpty()
                ? builder.message
                : builder.diagnostic;
    }

    /**
     * Starts building a structured, sanitized exception.
     *
     * @param code the official error category
     * @param message the non-secret operation description
     * @return a new exception builder
     */
    public static Builder builder(ErrorCode code, String message) {
        return new Builder(code, message);
    }

    /**
     * Returns the safe five-character SQLSTATE when available.
     *
     * @return the safe SQLSTATE, or null when absent
     */
    public String getSqlState() {
        return sqlState;
    }

    /**
     * Returns the recorded transaction commit outcome.
     *
     * @return the recorded transaction outcome
     */
    public String getCommitOutcome() {
        return commitOutcome;
    }

    /**
     * Returns the lifecycle stage where the failure occurred.
     *
     * @return the stage name such as connect, execute, commit, analyze, or client
     */
    public String getStage() {
        return stage;
    }

    /**
     * Reports whether an established database connection was lost during the operation.
     *
     * @return true when the failure indicates a lost connection
     */
    public boolean isConnectionLost() {
        return isConnectionLost;
    }

    /**
     * Reports whether the failure resulted from a connect, statement, lock, or request timeout.
     *
     * @return true when the failure indicates a timeout
     */
    public boolean isTimedOut() {
        return isTimedOut;
    }

    /**
     * Returns the classified, sanitized diagnostic text without credentials or row values.
     *
     * @return the sanitized diagnostic summary
     */
    public String getDiagnostic() {
        return diagnostic;
    }

    /**
     * Reports whether automatic replay is permitted.
     *
     * @return false because automatic write replay is disabled
     */
    public boolean isRetryable() {
        return false;
    }

    /**
     * Creates a redacted closed-client error.
     *
     * @return a credential-free closed-client exception
     */
    public static OpenGaussMilvusException closed() {
        String message = "The openGauss Milvus client is closed or unavailable";
        return builder(ErrorCode.CLIENT_ERROR, message)
                .commitOutcome("not_started")
                .stage(STAGE_CLIENT)
                .diagnostic(message)
                .build();
    }

    /**
     * Fluent builder for structured, sanitized {@link OpenGaussMilvusException} instances.
     *
     * @since 0.1.0
     */
    public static final class Builder {
        private final ErrorCode code;
        private final String message;
        private String sqlState;
        private String commitOutcome;
        private String stage = STAGE_CLIENT;
        private boolean isConnectionLost;
        private boolean isTimedOut;
        private String diagnostic;

        private Builder(ErrorCode code, String message) {
            this.code = code;
            this.message = message;
            this.diagnostic = message;
        }

        /**
         * Sets the optional five-character SQLSTATE.
         *
         * @param value the candidate SQLSTATE
         * @return this builder
         */
        public Builder sqlState(String value) {
            this.sqlState = value;
            return this;
        }

        /**
         * Sets the recorded transaction commit outcome.
         *
         * @param value the commit outcome
         * @return this builder
         */
        public Builder commitOutcome(String value) {
            this.commitOutcome = value;
            return this;
        }

        /**
         * Sets the lifecycle stage.
         *
         * @param value the stage name
         * @return this builder
         */
        public Builder stage(String value) {
            this.stage = value;
            return this;
        }

        /**
         * Sets whether an established connection was lost.
         *
         * @param isLost whether the connection was lost
         * @return this builder
         */
        public Builder connectionLost(boolean isLost) {
            this.isConnectionLost = isLost;
            return this;
        }

        /**
         * Sets whether the failure was caused by a timeout.
         *
         * @param isTimeout whether the operation timed out
         * @return this builder
         */
        public Builder timedOut(boolean isTimeout) {
            this.isTimedOut = isTimeout;
            return this;
        }

        /**
         * Sets the sanitized classification diagnostic text.
         *
         * @param value the credential-free diagnostic summary
         * @return this builder
         */
        public Builder diagnostic(String value) {
            this.diagnostic = value;
            return this;
        }

        /**
         * Builds the immutable exception.
         *
         * @return the constructed {@link OpenGaussMilvusException}
         */
        public OpenGaussMilvusException build() {
            return new OpenGaussMilvusException(this);
        }
    }
}
