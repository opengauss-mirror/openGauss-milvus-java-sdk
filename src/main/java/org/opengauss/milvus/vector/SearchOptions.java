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

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.vector.request.SearchReq;

import org.opengauss.milvus.index.IndexDefinition;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.FieldDefinition;

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * Validates public advanced options and translates only explicit supported metric boundaries.
 *
 * @since 0.1.0
 */
final class SearchOptions {
    private static final List<String> RANGE_AND_TUNING =
            Arrays.asList("radius", "range_filter", "ef", "nprobe");
    private static final String SPARSE_DROP_RATIO = "drop_ratio_search";

    private final int decimals;
    private final List<Double> range;
    private final Optional<FieldDefinition> group;
    private final Map<String, Integer> settings;

    private SearchOptions(
            int decimals,
            List<Double> range,
            Optional<FieldDefinition> group,
            Map<String, Integer> settings) {
        this.decimals = decimals;
        this.range = range;
        this.group = group;
        this.settings = settings;
    }

    static SearchOptions from(
            SearchReq request, IndexDefinition index, CollectionDefinition collection) {
        Checks.require(
                request.getRoundDecimal() >= -1 && request.getRoundDecimal() <= 6,
                "roundDecimal requires -1..6");
        Map<String, Object> parameters =
                request.getSearchParams() == null
                        ? Collections.emptyMap()
                        : request.getSearchParams();
        Checks.require(
                parameters.keySet().stream()
                        .allMatch(key -> isRangeOrTuning(key) || SPARSE_DROP_RATIO.equals(key)),
                "Unsupported search parameter");
        if (parameters.containsKey(SPARSE_DROP_RATIO)) {
            Checks.require(
                    collection.field(index.getFieldName()).getType() == DataType.SparseFloatVector
                            && !index.isPhysical()
                            && decimal(parameters.get(SPARSE_DROP_RATIO)).signum() == 0,
                    "drop_ratio_search is supported only at zero for exact sparse search");
        }
        return new SearchOptions(
                request.getRoundDecimal(),
                range(parameters, index.getMetric()),
                grouping(request, collection),
                tuning(parameters, index));
    }

    static boolean isRangeOrTuning(String key) {
        return RANGE_AND_TUNING.contains(key);
    }

    private static Optional<FieldDefinition> grouping(
            SearchReq request, CollectionDefinition collection) {
        String name = request.getGroupByFieldName();
        if (name == null || name.isEmpty()) {
            Checks.require(
                    request.getGroupSize() == null && request.getStrictGroupSize() == null,
                    "groupSize and strictGroupSize require groupByFieldName");
            return Optional.empty();
        }
        Checks.require(
                request.getGroupSize() == null || request.getGroupSize() == 1,
                "Only groupSize=1 is supported");
        FieldDefinition field = collection.field(name);
        Checks.require(
                Arrays.asList(
                                DataType.Int8,
                                DataType.Int16,
                                DataType.Int32,
                                DataType.Int64,
                                DataType.Bool,
                                DataType.VarChar)
                        .contains(field.getType()),
                "Grouping requires a declared integer, boolean or VARCHAR field");
        return Optional.of(field);
    }

    private static List<Double> range(
            Map<String, Object> parameters, IndexParam.MetricType metric) {
        Checks.require(
                parameters.containsKey("radius") || !parameters.containsKey("range_filter"),
                "range_filter requires radius");
        if (!parameters.containsKey("radius")) {
            return Collections.emptyList();
        }
        double radius = number(parameters.get("radius"));
        boolean isDistance =
                metric == IndexParam.MetricType.L2
                        || metric == IndexParam.MetricType.HAMMING
                        || metric == IndexParam.MetricType.JACCARD;
        List<Double> result = new ArrayList<>();
        result.add(distanceBound(radius, metric));
        if (parameters.containsKey("range_filter")) {
            double lower = number(parameters.get("range_filter"));
            Checks.require(
                    isDistance ? radius > lower : lower > radius,
                    "Range bounds are reversed or empty");
            result.add(distanceBound(lower, metric));
        }
        return result;
    }

    private static double distanceBound(double value, IndexParam.MetricType metric) {
        switch (metric) {
            case L2:
                Checks.require(value >= 0, "L2 bounds must be nonnegative");
                return Math.sqrt(value);
            case IP:
                return -value;
            case COSINE:
                return Double.sum(1D, -value);
            default:
                return value;
        }
    }

    private static Map<String, Integer> tuning(
            Map<String, Object> parameters, IndexDefinition index) {
        Map<String, Integer> result = new LinkedHashMap<>();
        if (parameters.containsKey("ef")) {
            Checks.require(
                    index.getResolvedIndexType() == IndexParam.IndexType.HNSW,
                    "ef requires a physical HNSW index");
            result.put("hnsw_ef_search", integer(parameters.get("ef"), 1000));
        }
        if (parameters.containsKey("nprobe")) {
            Checks.require(
                    index.getResolvedIndexType() == IndexParam.IndexType.IVF_FLAT
                            || index.getResolvedIndexType() == IndexParam.IndexType.BIN_IVF_FLAT,
                    "nprobe requires a physical IVF index");
            result.put(
                    "ivfflat_probes",
                    integer(parameters.get("nprobe"), index.getParameters().get("nlist")));
        }
        return result;
    }

    private static double number(Object value) {
        double parsed = decimal(value).doubleValue();
        Checks.require(Double.isFinite(parsed), "Search option must be finite");
        return parsed;
    }

    private static BigDecimal decimal(Object value) {
        Checks.require(
                value instanceof Number || value instanceof String,
                "Search option requires a number");
        return Checks.decimal(value, "Search option must be a finite number");
    }

    private static int integer(Object value, int maximum) {
        Checks.require(
                value instanceof Number || value instanceof String,
                "Search tuning requires an integer");
        String reason = "Search tuning requires an exact integer";
        int parsed = Checks.exactInteger(Checks.decimal(value, reason), reason);
        Checks.require(parsed >= 1 && parsed <= maximum, "Search tuning is out of range");
        return parsed;
    }

    String rangePredicate() {
        return range.isEmpty()
                ? "TRUE"
                : "\"__distance\" < ?" + (range.size() == 2 ? " AND \"__distance\" >= ?" : "");
    }

    List<Double> rangeParameters() {
        return new ArrayList<>(range);
    }

    Optional<FieldDefinition> group() {
        return group;
    }

    Map<String, Integer> settings() {
        return new LinkedHashMap<>(settings);
    }

    float round(float score) {
        return decimals < 0
                ? score
                : new BigDecimal(Float.toString(score))
                        .setScale(decimals, RoundingMode.HALF_UP)
                        .floatValue();
    }
}
