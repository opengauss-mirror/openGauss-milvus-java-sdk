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

import org.opengauss.milvus.connection.CursorLease;

/** Close-only fixture for registry and cursor ownership tests without a query executor. */
public final class RegistryTestIterator implements ManagedIterator {
    private final CursorLease lease;
    private final IteratorRegistry.Registration registration;

    /**
     * Creates a registered resource with an optional cursor lease.
     *
     * @param lease cursor owned by this resource, or null
     * @param registration registry slot owned by this resource
     */
    public RegistryTestIterator(CursorLease lease, IteratorRegistry.Registration registration) {
        this.lease = lease;
        this.registration = registration;
    }

    @Override
    public void close() {
        try {
            if (lease != null) {
                lease.close();
            }
        } finally {
            registration.released();
        }
    }
}
