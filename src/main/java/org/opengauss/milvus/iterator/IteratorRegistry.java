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

package org.opengauss.milvus.iterator;

import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.connection.CursorLease;
import org.opengauss.milvus.connection.JdbcDiagnostics;
import org.opengauss.milvus.schema.Checks;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.function.Function;

/**
 * Limits independent iterator leases and releases registered iterator resources.
 *
 * @since 0.1.0
 */
public final class IteratorRegistry implements AutoCloseable {
    private final Set<Registration> entries = new LinkedHashSet<>();
    private boolean isClosed;

    /**
     * Reserves a slot under the registry monitor, constructs the iterator without holding the lock,
     * and publishes it only if the registry remains open.
     *
     * @param factory creates an iterator with its assigned slot
     * @param <T> the managed iterator type
     * @return the newly registered cursor
     */
    public <T extends ManagedIterator> T open(Function<Registration, T> factory) {
        Registration registration;
        synchronized (this) {
            if (isClosed) {
                throw OpenGaussMilvusException.closed();
            }
            Checks.require(entries.size() < 8, "At most 8 active iterators are supported");
            registration = new Registration();
            entries.add(registration);
        }
        boolean isPublished = false;
        try {
            T iterator = factory.apply(registration);
            boolean isRejected;
            synchronized (this) {
                if (isClosed || registration.isClosing) {
                    isRejected = true;
                    registration.isClosing = true;
                    registration.pending = null;
                    entries.remove(registration);
                } else {
                    isRejected = false;
                    registration.iterator = iterator;
                    registration.pending = null;
                }
            }
            if (isRejected) {
                closeRejectedIterator(iterator);
                throw OpenGaussMilvusException.closed();
            }
            isPublished = true;
            return iterator;
        } catch (OpenGaussMilvusException | IllegalArgumentException | IllegalStateException
                | UnsupportedOperationException | NullPointerException failure) {
            closeRegistrationAfterFailure(registration, failure);
            throw failure;
        } finally {
            if (!isPublished) {
                closeRegistrationQuietly(registration);
            }
        }
    }

    private static void closeRejectedIterator(ManagedIterator iterator) {
        try {
            iterator.close();
        } catch (OpenGaussMilvusException | IllegalArgumentException | IllegalStateException cleanup) {
            OpenGaussMilvusException closed = OpenGaussMilvusException.closed();
            closed.addSuppressed(JdbcDiagnostics.failure(
                    "Iterator construction cleanup failed", cleanup, "unknown"));
            throw closed;
        }
    }

    private static void closeRegistrationAfterFailure(Registration registration, RuntimeException failure) {
        try {
            registration.close();
        } catch (OpenGaussMilvusException | IllegalArgumentException | IllegalStateException cleanup) {
            failure.addSuppressed(JdbcDiagnostics.failure(
                    "Iterator construction cleanup failed", cleanup, "unknown"));
        }
    }

    private static void closeRegistrationQuietly(Registration registration) {
        try {
            registration.close();
        } catch (OpenGaussMilvusException | IllegalArgumentException | IllegalStateException ignored) {
            // Unexpected non-caught termination already propagates to caller.
        }
    }

    /**
     * Prevents new iterators from registering while client close drains in-flight work.
     */
    public synchronized void stopAdmission() {
        isClosed = true;
    }

    /**
     * Closes all tracked leases without holding the registry lock while waiting for next().
     */
    @Override
    public void close() {
        List<Registration> snapshot;
        synchronized (this) {
            isClosed = true;
            snapshot = new ArrayList<>(entries);
        }
        OpenGaussMilvusException failure = null;
        for (Registration registration : snapshot) {
            try {
                registration.close();
            } catch (OpenGaussMilvusException diagnostic) {
                if (failure == null) {
                    failure = diagnostic;
                    continue;
                }
                if (failure != diagnostic) {
                    failure.addSuppressed(diagnostic);
                }
            }
        }
        if (failure != null) {
            throw failure;
        }
    }

    /** Keeps the cursor owned before JDBC initialization and until a published iterator takes over. */
    public final class Registration {
        private CursorLease pending;
        private ManagedIterator iterator;
        private boolean isClosing;

        private Registration() {
        }

        /**
         * Attaches the concrete cursor before its first JDBC call.
         *
         * @param cursor the borrowed cursor lease
         */
        public void retain(CursorLease cursor) {
            boolean isRejected;
            synchronized (IteratorRegistry.this) {
                if (isClosed || isClosing) {
                    isRejected = true;
                } else {
                    isRejected = false;
                    pending = cursor;
                }
            }
            if (isRejected) {
                try {
                    if (cursor != null) {
                        cursor.close();
                    }
                } catch (OpenGaussMilvusException | IllegalArgumentException | IllegalStateException cleanup) {
                    OpenGaussMilvusException closed = OpenGaussMilvusException.closed();
                    closed.addSuppressed(JdbcDiagnostics.failure(
                            "Iterator construction cleanup failed", cleanup, "unknown"));
                    throw closed;
                }
                throw OpenGaussMilvusException.closed();
            }
        }

        void released() {
            synchronized (IteratorRegistry.this) {
                isClosing = true;
                pending = null;
                iterator = null;
                entries.remove(this);
            }
        }

        private void close() {
            ManagedIterator active;
            CursorLease cursor;
            synchronized (IteratorRegistry.this) {
                isClosing = true;
                active = iterator;
                cursor = pending;
                iterator = null;
                pending = null;
                entries.remove(this);
            }
            if (active != null) {
                active.close();
                return;
            }
            if (cursor != null) {
                cursor.close();
            }
        }
    }
}
