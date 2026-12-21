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

package org.opengauss.milvus.index;

import io.milvus.v2.common.IndexParam;

import org.opengauss.milvus.schema.Checks;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Whitelists public build parameters and validates exact SQL option integers.
 *
 * @since 0.1.0
 */
final class AnnOptions {
    private AnnOptions() {}

    static Map<String, Integer> normalize(IndexParam.IndexType type, Map<String, ?> supplied) {
        Map<String, ?> input = supplied == null ? Collections.emptyMap() : supplied;
        Map<String, Integer> result = new LinkedHashMap<>();
        if (type == IndexParam.IndexType.HNSW) {
            Checks.require(
                    input.keySet().stream()
                            .allMatch(key -> "M".equals(key) || "efConstruction".equals(key)),
                    "HNSW accepts only M and efConstruction");
            int connections = integer(input, "M", 16, 2, 100);
            int construction = integer(input, "efConstruction", Math.max(64, connections), connections, 1000);
            result.put("M", connections);
            result.put("efConstruction", Math.max(2 * connections, construction));
        } else if (type == IndexParam.IndexType.IVF_FLAT
                || type == IndexParam.IndexType.BIN_IVF_FLAT) {
            Checks.require(
                    input.keySet().stream().allMatch("nlist"::equals), "IVF accepts only nlist");
            result.put("nlist", integer(input, "nlist", 128, 1, 32768));
        } else {
            Checks.require(input.isEmpty(), "Exact search does not accept tuning parameters");
        }
        return result;
    }

    private static int integer(
            Map<String, ?> values, String key, int fallback, int minimum, int maximum) {
        if (!values.containsKey(key)) {
            return fallback;
        }
        Object value = values.get(key);
        Checks.require(
                value instanceof Number || value instanceof String,
                "Index option requires an integer");
        String reason = "Index option requires an exact finite integer: " + key;
        int result = Checks.exactInteger(Checks.decimal(value, reason), reason);
        Checks.require(result >= minimum && result <= maximum, "Index option is out of range: " + key);
        return result;
    }
}
