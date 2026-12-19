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

package org.opengauss.milvus.vector;

import io.milvus.v2.common.IndexParam;

import org.opengauss.milvus.schema.Checks;

/**
 * Exact database distance to the public Milvus float-score convention.
 *
 * @since 0.1.0
 */
public enum Metric {
    L2("<->"),
    IP("<#>"),
    COSINE("<=>"),
    HAMMING("<~>"),
    JACCARD("<%>"),
    BM25("<&>");

    private final String operator;

    Metric(String operator) {
        this.operator = operator;
    }

    /**
     * Resolves only the three supported public metric names.
     *
     * @param type the supported field type
     * @return the matching supported metric
     */
    public static Metric from(IndexParam.MetricType type) {
        Checks.require(
                type != null
                        && java.util.EnumSet.of(
                                        IndexParam.MetricType.L2,
                                        IndexParam.MetricType.IP,
                                        IndexParam.MetricType.COSINE,
                                        IndexParam.MetricType.HAMMING,
                                        IndexParam.MetricType.JACCARD,
                                        IndexParam.MetricType.BM25)
                                .contains(type),
                "Unsupported search metric");
        return valueOf(type.name());
    }

    /**
     * Returns a whitelisted SQL distance operator.
     *
     * @return a whitelisted SQL distance operator
     */
    public String operator() {
        return operator;
    }

    /**
     * Squares L2 distance, negates inner-product distance and converts cosine distance to similarity.
     *
     * @param distance the finite database distance before metric conversion
     * @return the finite public Float score in the metric convention
     */
    public float score(double distance) {
        Checks.require(Double.isFinite(distance), "Database vector distance is not finite");
        double value;
        switch (this) {
            case L2:
                value = Math.pow(distance, 2.0D);
                break;
            case IP:
            case BM25:
                value = -distance;
                break;
            case HAMMING:
            case JACCARD:
                value = distance;
                break;
            default:
                value = Double.sum(1.0D, -distance);
                break;
        }
        Checks.require(
                Float.isFinite((float) value), "Vector score exceeds the public Float range");
        return (float) value;
    }
}
