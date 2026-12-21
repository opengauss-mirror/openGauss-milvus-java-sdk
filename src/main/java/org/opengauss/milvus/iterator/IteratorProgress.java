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
import org.opengauss.milvus.iterator.IteratorRegistry.Registration;

import java.util.ArrayList;
import java.util.List;

/**
 * Tracks registry ownership and the position in a materialized snapshot, when present.
 */
final class IteratorProgress<T> {
    private final Registration registration;
    private List<T> snapshot;
    private int position;
    private State state = State.OPEN;

    IteratorProgress(Registration registration) {
        this.registration = registration;
    }

    IteratorProgress(Registration registration, List<T> snapshot) {
        this(registration);
        this.snapshot = new ArrayList<>(snapshot);
    }

    boolean canRead() {
        if (state == State.CLOSED) {
            throw OpenGaussMilvusException.closed();
        }
        return isOpen();
    }

    boolean isOpen() {
        return state == State.OPEN;
    }

    List<T> page(int batchSize) {
        int end = position + Math.min(snapshot.size() - position, batchSize);
        List<T> page = new ArrayList<>(snapshot.subList(position, end));
        position = end;
        if (position == snapshot.size()) {
            release(State.EXHAUSTED);
        }
        return page;
    }

    void release(State target) {
        if (isOpen()) {
            snapshot = null;
            state = target;
            registration.released();
        }
    }

    enum State {
        OPEN,
        EXHAUSTED,
        CLOSED
    }
}
