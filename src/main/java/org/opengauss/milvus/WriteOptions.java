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

import org.opengauss.milvus.schema.Checks;

/**
 * Controls batch transfer and the storage settings for newly created collections.
 *
 * @since 0.1.0
 */
public final class WriteOptions {
    /**
     * The default automatic transfer policy and fillfactor for new collections.
     */
    public static final WriteOptions DEFAULT = new WriteOptions("auto", 512, 8 * 1024 * 1024,
            256L * 1024 * 1024, 100);

    private final boolean isBinaryEnabled;
    private final int minRows;
    private final int bufferBytes;
    private final long maxBytes;
    private final int fillfactor;

    /**
     * Applies one batch transport policy to a client.
     *
     * @param binaryWrite auto or off
     * @param minRows minimum rows to select COPY
     * @param bufferBytes maximum in-memory COPY staging buffer
     * @param maxBytes maximum binary frame size before selecting text
     * @param fillfactor new collection table fillfactor from 50 through 100
     */
    public WriteOptions(String binaryWrite, int minRows, int bufferBytes, long maxBytes, int fillfactor) {
        Checks.require("auto".equals(binaryWrite) || "off".equals(binaryWrite),
                "binaryWrite requires auto or off");
        Checks.require(minRows > 0 && bufferBytes > 0 && maxBytes >= bufferBytes,
                "Binary write bounds must be positive and bufferBytes cannot exceed maxBytes");
        Checks.require(fillfactor >= 50 && fillfactor <= 100, "Write fillfactor requires 50..100");
        this.isBinaryEnabled = "auto".equals(binaryWrite);
        this.minRows = minRows;
        this.bufferBytes = bufferBytes;
        this.maxBytes = maxBytes;
        this.fillfactor = fillfactor;
    }

    public boolean isBinaryEnabled() {
        return isBinaryEnabled;
    }

    public int getMinRows() {
        return minRows;
    }

    public int getBufferBytes() {
        return bufferBytes;
    }

    public long getMaxBytes() {
        return maxBytes;
    }

    public int getFillfactor() {
        return fillfactor;
    }
}
