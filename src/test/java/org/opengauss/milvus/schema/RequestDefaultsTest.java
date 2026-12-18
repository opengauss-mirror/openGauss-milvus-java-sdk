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

package org.opengauss.milvus.schema;

import static org.junit.Assert.assertThrows;

import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.BinaryVec;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;

import java.nio.ByteBuffer;
import java.util.Collections;

/**
 * Keeps allowed payloads out of unsupported-option inspection on modular JDK runtimes.
 *
 * @since 0.1.0
 */
public class RequestDefaultsTest {
    @Test
    public void supportedBinaryPayloadSkipsReflectiveJsonInspection() {
        SearchReq request =
                SearchReq.builder()
                        .collectionName("items")
                        .limit(1)
                        .data(
                                Collections.singletonList(
                                        new BinaryVec(ByteBuffer.wrap(new byte[] {1, 2}))))
                        .build();
        ReadRequestChecks.check(request);
    }

    @Test
    public void unsupportedOptionsRemainRejectedBesideAnAllowedBinaryPayload() {
        SearchReq request =
                SearchReq.builder()
                        .collectionName("items")
                        .limit(1)
                        .data(
                                Collections.singletonList(
                                        new BinaryVec(ByteBuffer.wrap(new byte[] {1, 2}))))
                        .timezone("UTC")
                        .build();
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        ReadRequestChecks.check(request));
    }
}
