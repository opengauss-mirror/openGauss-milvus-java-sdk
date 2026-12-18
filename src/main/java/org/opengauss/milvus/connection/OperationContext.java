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

/**
 * Per-operation execution context carrying the entry-frozen logical database snapshot,
 * monotonic deadline, nesting state, and borrowed main connection lease.
 *
 * @since 0.1.0
 */
public final class OperationContext {
    private final boolean isRouted;
    private final String effectiveDatabase;
    private final long deadlineNanos;
    private JdbcSession.MainLease mainLease;
    private String transactionSchema;
    private int transactionDepth;
    private boolean isNested;
    private boolean isLastTransactionUnknown;

    private OperationContext(boolean isRouted, String effectiveDatabase, long deadlineNanos) {
        this.isRouted = isRouted;
        this.effectiveDatabase = effectiveDatabase;
        this.deadlineNanos = deadlineNanos;
    }

    /**
     * Creates a routed context whose logical database and deadline are frozen at operation entry.
     *
     * @param effectiveDatabase the frozen effective logical database name, or null if explicitly omitted
     * @param deadlineNanos the monotonic deadline in nanoseconds
     * @return the newly created routed operation context
     */
    public static OperationContext routed(String effectiveDatabase, long deadlineNanos) {
        return new OperationContext(true, effectiveDatabase, deadlineNanos);
    }

    /**
     * Creates an unrouted context for root/session operations outside logical namespace routing.
     *
     * @param deadlineNanos the monotonic deadline in nanoseconds
     * @return the newly created unrouted operation context
     */
    public static OperationContext unrouted(long deadlineNanos) {
        return new OperationContext(false, null, deadlineNanos);
    }

    /**
     * Reports whether this operation runs inside logical namespace routing.
     *
     * @return whether logical database resolution applies to transactions in this context
     */
    public boolean isRouted() {
        return isRouted;
    }

    /**
     * Returns the effective logical database frozen at public operation entry.
     *
     * @return the frozen effective logical database name, or null when unrouted
     */
    public String effectiveDatabase() {
        return effectiveDatabase;
    }

    /**
     * Returns the monotonic request deadline in nanoseconds.
     *
     * @return the entry-frozen nanoTime deadline
     */
    public long deadlineNanos() {
        return deadlineNanos;
    }

    /**
     * Reports whether execution is currently inside a nested internal call reusing the active lease.
     *
     * @return whether the current call is nested inside an outer transaction
     */
    public boolean isNested() {
        return isNested;
    }

    /**
     * Reports whether this operation currently holds a borrowed main connection lease.
     *
     * @return whether a main connection lease is attached
     */
    public boolean hasMainLease() {
        return mainLease != null;
    }

    /**
     * Returns the resolved physical SQL schema for the active transaction, if any.
     *
     * @return the resolved transaction schema or null outside an active routed transaction
     */
    public String transactionSchema() {
        return transactionSchema;
    }

    JdbcSession.MainLease mainLease() {
        return mainLease;
    }

    void attachLease(JdbcSession.MainLease lease) {
        mainLease = lease;
    }

    void detachLease() {
        mainLease = null;
    }

    void setTransactionSchema(String schema) {
        transactionSchema = schema;
    }

    boolean isInTransaction() {
        return transactionDepth > 0;
    }

    void enterTransaction() {
        transactionDepth++;
        isNested = transactionDepth > 1;
    }

    void exitTransaction() {
        if (transactionDepth > 0) {
            transactionDepth--;
        }
        isNested = transactionDepth > 1;
    }

    boolean isLastTransactionUnknown() {
        return isLastTransactionUnknown;
    }

    void setLastTransactionUnknown(boolean isUnknown) {
        isLastTransactionUnknown = isUnknown;
    }
}
