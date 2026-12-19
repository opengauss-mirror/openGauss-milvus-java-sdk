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
import io.milvus.v2.service.vector.request.AnnSearchReq;
import io.milvus.v2.service.vector.request.HybridSearchReq;
import io.milvus.v2.service.vector.request.SearchReq;

import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.ReadRequestChecks;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Copies supported hybrid routes and validates common query positions and bounded candidate work.
 *
 * @since 0.1.0
 */
public final class HybridRequest {
    private final List<SearchReq> routes;
    private final int limit;
    private final int offset;
    private final int roundDecimal;

    private HybridRequest(HybridSearchReq request, List<SearchReq> routes) {
        this.routes = Collections.unmodifiableList(new ArrayList<>(routes));
        limit = (int) request.getLimit();
        offset = (int) request.getOffset();
        roundDecimal = request.getRoundDecimal();
    }

    /**
     * Checks aliases and unknown options before borrowing execution resources or producing candidates.
     *
     * @param request the caller-owned official hybrid request
     * @return independently built route requests and the final result window
     */
    public static HybridRequest from(HybridSearchReq request) {
        Checks.name(request.getCollectionName());
        Checks.database(request.getDatabaseName());
        ReadRequestChecks.check(request);
        validateWindow(request);
        List<SearchReq> routes = new ArrayList<>();
        long candidates = 0L;
        int count = -1;
        for (AnnSearchReq route : request.getSearchRequests()) {
            SearchReq converted = route(request, route);
            int current = converted.getData().size();
            Checks.require(
                    count < 0 || count == current, "Hybrid routes require matching query counts");
            count = current;
            candidates += converted.getLimit() * current;
            Checks.require(candidates <= 16384, "Hybrid aggregate candidate budget exceeds 16384");
            routes.add(converted);
        }
        return new HybridRequest(request, routes);
    }

    private static void validateWindow(HybridSearchReq request) {
        Checks.require(
                request.getLimit() > 0
                        && request.getLimit() <= 16384
                        && request.getOffset() >= 0
                        && request.getOffset() <= 16384 - request.getLimit(),
                "Hybrid result window requires 1..16384 candidates");
        Checks.require(
                request.getRoundDecimal() >= -1 && request.getRoundDecimal() <= 6,
                "Hybrid roundDecimal requires -1..6");
    }

    private static SearchReq route(HybridSearchReq parent, AnnSearchReq request) {
        Checks.fieldReference(request.getVectorFieldName());
        Checks.require(
                request.getLimit() > 0 && request.getLimit() <= 16384,
                "Hybrid route limit requires 1..16384 candidates");
        Checks.require(
                request.getVectors() != null
                        && !request.getVectors().isEmpty()
                        && request.getVectors().size() <= 128,
                "Hybrid route requires 1..128 queries");
        Map<String, Object> parameters = RouteParameters.parse(request.getParams());
        IndexParam.MetricType metric = metric(request, parameters.remove("metric_type"));
        return SearchReq.builder()
                .databaseName(parent.getDatabaseName())
                .collectionName(parent.getCollectionName())
                .partitionNames(copy(parent.getPartitionNames()))
                .annsField(request.getVectorFieldName())
                .metricType(metric)
                .limit(request.getLimit())
                .data(new ArrayList<>(request.getVectors()))
                .outputFields(copy(parent.getOutFields()))
                .filter(ReadRequestChecks.routeFilter(request))
                .filterTemplateValues(
                        request.getFilterTemplateValues() == null
                                ? Collections.emptyMap()
                                : new LinkedHashMap<>(request.getFilterTemplateValues()))
                .searchParams(parameters)
                .consistencyLevel(parent.getConsistencyLevel())
                .build();
    }

    private static List<String> copy(List<String> values) {
        return values == null ? Collections.emptyList() : new ArrayList<>(values);
    }

    private static IndexParam.MetricType metric(AnnSearchReq request, Object value) {
        IndexParam.MetricType metric = request.getMetricType();
        if (value == null) {
            return metric;
        }
        IndexParam.MetricType declared;
        try {
            declared =
                    IndexParam.MetricType.valueOf(
                            String.class.cast(value).toUpperCase(java.util.Locale.ROOT));
        } catch (IllegalArgumentException failed) {
            Checks.require(false, "Unknown hybrid route metric");
            throw new IllegalStateException("Invalid metric");
        }
        Checks.require(
                metric == null || metric == declared, "Conflicting route metric declarations");
        return declared;
    }

    /**
     * Returns the copied route requests in caller order.
     *
     * @return independently allocated route requests
     */
    public List<SearchReq> routes() {
        return new ArrayList<>(routes);
    }

    /**
     * Returns the validated final result count.
     *
     * @return its bounded positive count
     */
    public int limit() {
        return limit;
    }

    /**
     * Returns the final offset after fusion.
     *
     * @return its bounded nonnegative value
     */
    public int offset() {
        return offset;
    }

    /**
     * Returns the final rounding precision.
     *
     * @return -1 or 0..6
     */
    public int roundDecimal() {
        return roundDecimal;
    }
}
