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

import org.opengauss.milvus.schema.Checks;

import java.math.BigDecimal;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Normalizes the explicitly supported native BM25 coefficients without passing arbitrary SQL.
 *
 * @since 0.1.0
 */
final class Bm25Options {
    private Bm25Options() {}

    static Map<String, Double> normalize(Map<String, ?> supplied) {
        Map<String, Double> result = new LinkedHashMap<>();
        result.put("bm25_k1", 1.2D);
        result.put("bm25_b", 0.75D);
        if (supplied == null) {
            return result;
        }
        Checks.require(
                supplied.keySet().stream().allMatch(Arrays.asList("bm25_k1", "bm25_b")::contains),
                "Unsupported BM25 build parameter");
        for (Map.Entry<String, ?> entry : supplied.entrySet()) {
            BigDecimal number = Checks.decimal(
                    entry.getValue(), "BM25 coefficients require finite numbers");
            int maximum = entry.getKey().equals("bm25_k1") ? 3 : 1;
            Checks.require(
                    number.signum() >= 0 && number.compareTo(BigDecimal.valueOf(maximum)) <= 0,
                    "BM25 requires 0<=k1<=3 and 0<=b<=1");
            result.put(entry.getKey(), number.doubleValue());
        }
        return result;
    }
}
