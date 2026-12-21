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

import io.milvus.v2.exception.ErrorCode;
import io.milvus.v2.service.vector.response.SearchResp;

import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.iterator.IteratorProgress.State;
import org.opengauss.milvus.iterator.IteratorRegistry.Registration;

import java.util.Collections;
import java.util.List;

/**
 * Pages one explicitly bounded search snapshot; it is not a native streaming/token iterator.
 *
 * @since 0.1.0
 */
public final class OpenGaussSearchIterator implements ManagedIterator {
    private final int batchSize;
    private final long deadline;
    private final IteratorProgress<SearchResp.SearchResult> progress;

    /**
     * Takes an already validated finite snapshot and its assigned registry slot.
     *
     * @param hits the independent finite search results
     * @param batchSize the validated positive page size
     * @param deadline the lifetime endpoint in monotonic nanoseconds
     * @param registration the snapshot's assigned registry slot
     */
    public OpenGaussSearchIterator(
            List<SearchResp.SearchResult> hits, int batchSize, long deadline, Registration registration) {
        this.batchSize = batchSize;
        this.deadline = deadline;
        this.progress = new IteratorProgress<>(registration, hits);
    }

    /**
     * Reads one page from the fixed bounded result ordering.
     *
     * @return at most batchSize official search results, or an empty exhausted page
     */
    public synchronized List<SearchResp.SearchResult> next() {
        if (!progress.canRead()) {
            return Collections.emptyList();
        }
        if (deadline - System.nanoTime() <= 0) {
            close();
            throw new OpenGaussMilvusException(
                    ErrorCode.SERVER_ERROR,
                    "Search iterator lifetime expired",
                    "HYT00",
                    "not_started");
        }
        return progress.page(batchSize);
    }

    /**
     * Releases retained result references; repeated close is safe.
     */
    @Override
    public synchronized void close() {
        progress.release(State.CLOSED);
    }
}
