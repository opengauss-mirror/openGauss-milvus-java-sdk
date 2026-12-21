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

import java.lang.reflect.InvocationTargetException;

/**
 * Shared integration invocation support.
 *
 * @since 0.1.0
 */
final class ContractSupport {
    private ContractSupport() {}

    static Object invokeRaw(Object client, String operation, Object request) throws ReflectiveOperationException {
        return client.getClass().getMethod(operation, request.getClass()).invoke(client, request);
    }

    static Object invokeUnwrapped(Object client, String operation, Object request) throws Exception {
        try {
            return invokeRaw(client, operation, request);
        } catch (InvocationTargetException failure) {
            Throwable cause = failure.getCause();
            if (cause instanceof Exception) {
                throw (Exception) cause;
            }
            throw new AssertionError(cause);
        }
    }
}
