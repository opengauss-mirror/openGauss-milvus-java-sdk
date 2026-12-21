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

package org.opengauss.milvus.integration;

/**
 * Writes credential-free observations to stdout for external acceptance runners.
 *
 * @since 0.1.0
 */
public final class ReportOutput {
    private static final java.io.PrintWriter OUTPUT =
            new java.io.PrintWriter(
                    new java.io.OutputStreamWriter(
                            new java.io.FileOutputStream(java.io.FileDescriptor.out),
                            java.nio.charset.StandardCharsets.UTF_8),
                    true);

    private ReportOutput() {}

    /**
     * Emits one already-redacted UTF-8 observation line.
     *
     * @param text the redacted result line
     */
    public static void line(String text) {
        OUTPUT.println(text);
    }
}
