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

import io.milvus.response.QueryResultsWrapper;

import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.connection.CursorLease;
import org.opengauss.milvus.iterator.IteratorProgress.State;
import org.opengauss.milvus.iterator.IteratorRegistry.Registration;
import org.opengauss.milvus.vector.Projection;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Independent real SQL cursor returning official row records; no gRPC iterator state is fabricated.
 *
 * @since 0.1.0
 */
public final class OpenGaussQueryIterator implements ManagedIterator {
    private final CursorLease lease;
    private final Projection projection;
    private final int batchSize;
    private final IteratorProgress<QueryResultsWrapper.RowRecord> progress;

    /**
     * Binds a fully initialized cursor to its immutable projection and owning registry.
     *
     * @param lease the initialized independently owned cursor
     * @param projection the frozen field decoder
     * @param batchSize the validated positive page size
     * @param registration the cursor's assigned registry slot
     */
    public OpenGaussQueryIterator(
            CursorLease lease,
            Projection projection,
            int batchSize,
            Registration registration) {
        this.lease = lease;
        this.projection = projection;
        this.batchSize = batchSize;
        this.progress = new IteratorProgress<>(registration);
    }

    /**
     * Pages an already materialized, independently owned snapshot.
     *
     * @param snapshot the materialized rows to copy
     * @param batchSize the maximum rows returned per page
     * @param registration the snapshot's assigned registry slot
     */
    public OpenGaussQueryIterator(
            List<QueryResultsWrapper.RowRecord> snapshot, int batchSize, Registration registration) {
        this.lease = null;
        this.projection = null;
        this.batchSize = batchSize;
        this.progress = new IteratorProgress<>(registration, snapshot);
    }

    /**
     * Returns at most batchSize records; exhausted iterators continue returning empty batches.
     *
     * @return official row records from the creation statement view
     */
    public synchronized List<QueryResultsWrapper.RowRecord> next() {
        if (!progress.canRead()) {
            return Collections.emptyList();
        }
        if (lease == null) {
            return progress.page(batchSize);
        }
        try {
            List<QueryResultsWrapper.RowRecord> result = lease.fetch(batchSize, this::decode);
            if (result.size() < batchSize) {
                release(State.EXHAUSTED);
            }
            return result;
        } catch (RuntimeException | Error failure) {
            try {
                release(State.CLOSED);
            } catch (OpenGaussMilvusException cleanup) {
                failure.addSuppressed(cleanup);
            }
            throw failure;
        }
    }

    private List<QueryResultsWrapper.RowRecord> decode(java.sql.ResultSet rows)
            throws java.sql.SQLException {
        List<QueryResultsWrapper.RowRecord> batch = new ArrayList<>();
        while (rows.next()) {
            batch.add(Projection.rowRecord(projection.decode(rows, 1)));
        }
        return batch;
    }

    private void release(State target) {
        if (progress.isOpen()) {
            try {
                if (lease != null) {
                    lease.close();
                }
            } finally {
                progress.release(target);
            }
        }
    }

    /**
     * Closes the independent lease; repeated close is safe.
     */
    @Override
    public synchronized void close() {
        release(State.CLOSED);
    }
}
