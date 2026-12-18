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

import io.milvus.v2.service.vector.request.AnnSearchReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.HybridSearchReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.SearchReq;

import java.util.List;
import java.util.Objects;

/**
 * Supported read options shared by SQL parsers and async request admission.
 *
 * @since 0.1.0
 */
public final class ReadRequestChecks {
    private ReadRequestChecks() {}

    /**
     * Rejects unsupported options on an official GetReq before copying or execution.
     *
     * @param request the request to check
     */
    public static void check(GetReq request) {
        Checks.require(request != null && request.getClass() == GetReq.class,
                "Custom GetReq subclasses are unsupported");
        GetReq defaults = GetReq.builder().collectionName("baseline").build();
        Checks.require(Objects.equals(request.getClusterId(), defaults.getClusterId()),
                "Unsupported parameter: clusterId");
        Checks.require(Objects.equals(request.getRlsPrincipal(), defaults.getRlsPrincipal()),
                "Unsupported parameter: rlsPrincipal");
        Checks.require(Objects.equals(request.getSkipRls(), defaults.getSkipRls()),
                "Unsupported parameter: skipRls");
    }

    /**
     * Rejects unsupported options on an official QueryReq before copying or execution.
     *
     * @param request the request to check
     */
    public static void check(QueryReq request) {
        Checks.require(request != null && request.getClass() == QueryReq.class,
                "Custom QueryReq subclasses are unsupported");
        QueryReq defaults = QueryReq.builder().collectionName("baseline").build();
        Checks.require(Objects.equals(request.getClusterId(), defaults.getClusterId()),
                "Unsupported parameter: clusterId");
        Checks.require(Objects.equals(request.isIgnoreGrowing(), defaults.isIgnoreGrowing()),
                "Unsupported parameter: ignoreGrowing");
        Checks.require(Objects.equals(request.getTimezone(), defaults.getTimezone()),
                "Unsupported parameter: timezone");
        Checks.require(Objects.equals(request.getOrderByFields(), defaults.getOrderByFields()),
                "Unsupported parameter: orderByFields");
        Checks.require(Objects.equals(request.getQueryParams(), defaults.getQueryParams()),
                "Unsupported parameter: queryParams");
        Checks.require(Objects.equals(request.getGroupByFields(), defaults.getGroupByFields()),
                "Unsupported parameter: groupByFields");
        Checks.require(Objects.equals(request.getRlsPrincipal(), defaults.getRlsPrincipal()),
                "Unsupported parameter: rlsPrincipal");
        Checks.require(Objects.equals(request.getSkipRls(), defaults.getSkipRls()),
                "Unsupported parameter: skipRls");
    }

    /**
     * Rejects unsupported options on an official SearchReq before copying or execution.
     *
     * @param request the request to check
     */
    public static void check(SearchReq request) {
        Checks.require(request != null && request.getClass() == SearchReq.class,
                "Custom SearchReq subclasses are unsupported");
        SearchReq defaults = SearchReq.builder().build();
        Checks.require(Objects.equals(request.getClusterId(), defaults.getClusterId()),
                "Unsupported parameter: clusterId");
        Checks.require(Objects.equals(request.getIds(), defaults.getIds()),
                "Unsupported parameter: ids");
        Checks.require(Objects.equals(request.getGuaranteeTimestamp(), defaults.getGuaranteeTimestamp()),
                "Unsupported parameter: guaranteeTimestamp");
        Checks.require(Objects.equals(request.getGracefulTime(), defaults.getGracefulTime()),
                "Unsupported parameter: gracefulTime");
        Checks.require(Objects.equals(request.isIgnoreGrowing(), defaults.isIgnoreGrowing()),
                "Unsupported parameter: ignoreGrowing");
        Checks.require(Objects.equals(request.getTimezone(), defaults.getTimezone()),
                "Unsupported parameter: timezone");
        Checks.require(Objects.equals(request.getOrderByFields(), defaults.getOrderByFields()),
                "Unsupported parameter: orderByFields");
        Checks.require(Objects.equals(request.getRanker(), defaults.getRanker()),
                "Unsupported parameter: ranker");
        Checks.require(Objects.equals(request.getFunctionScore(), defaults.getFunctionScore()),
                "Unsupported parameter: functionScore");
        Checks.require(Objects.equals(request.getFunctionChains(), defaults.getFunctionChains()),
                "Unsupported parameter: functionChains");
        Checks.require(Objects.equals(request.getHighlighter(), defaults.getHighlighter()),
                "Unsupported parameter: highlighter");
        Checks.require(Objects.equals(request.getSearchAggregation(), defaults.getSearchAggregation()),
                "Unsupported parameter: searchAggregation");
        Checks.require(Objects.equals(request.getRlsPrincipal(), defaults.getRlsPrincipal()),
                "Unsupported parameter: rlsPrincipal");
        Checks.require(Objects.equals(request.getSkipRls(), defaults.getSkipRls()),
                "Unsupported parameter: skipRls");
        checkTopK(request.getTopK(), request.getLimit(), "Conflicting topK and limit");
    }

    /**
     * Rejects unsupported options on an official HybridSearchReq before copying or execution.
     *
     * @param request the request to check
     */
    public static void check(HybridSearchReq request) {
        Checks.require(request != null && request.getClass() == HybridSearchReq.class,
                "Custom HybridSearchReq subclasses are unsupported");
        HybridSearchReq defaults = HybridSearchReq.builder().build();
        Checks.require(Objects.equals(request.getClusterId(), defaults.getClusterId()),
                "Unsupported parameter: clusterId");
        Checks.require(Objects.equals(request.getGroupByFieldName(), defaults.getGroupByFieldName()),
                "Unsupported parameter: groupByFieldName");
        Checks.require(Objects.equals(request.getGroupSize(), defaults.getGroupSize()),
                "Unsupported parameter: groupSize");
        Checks.require(Objects.equals(request.getStrictGroupSize(), defaults.getStrictGroupSize()),
                "Unsupported parameter: strictGroupSize");
        Checks.require(Objects.equals(request.getRlsPrincipal(), defaults.getRlsPrincipal()),
                "Unsupported parameter: rlsPrincipal");
        Checks.require(Objects.equals(request.getSkipRls(), defaults.getSkipRls()),
                "Unsupported parameter: skipRls");
        checkTopK(request.getTopK(), request.getLimit(), "Conflicting hybrid topK and limit");
        List<AnnSearchReq> routes = request.getSearchRequests();
        Checks.require(routes != null && !routes.isEmpty() && routes.size() <= 4,
                "Hybrid search requires 1..4 routes");
        for (AnnSearchReq route : routes) {
            Checks.require(route != null, "Hybrid route is required");
            Checks.require(route != null && route.getClass() == AnnSearchReq.class,
                    "Custom AnnSearchReq subclasses are unsupported");
            AnnSearchReq routeDefaults = AnnSearchReq.builder().build();
            Checks.require(Objects.equals(route.getTimezone(), routeDefaults.getTimezone()),
                    "Unsupported parameter: timezone");
            checkTopK(route.getTopK(), route.getLimit(), "Conflicting route topK and limit");
            routeFilter(route);
        }
    }

    private static void checkTopK(int topK, long limit, String reason) {
        Checks.require(topK == 0 || topK == limit, reason);
    }

    /**
     * Resolves the filter shared by the two official hybrid-route aliases.
     *
     * @param route one supported hybrid route
     * @return the single expression used for SQL compilation
     */
    public static String routeFilter(AnnSearchReq route) {
        String expression = route.getExpr() == null ? "" : route.getExpr();
        String filter = route.getFilter() == null ? "" : route.getFilter();
        Checks.require(expression.isEmpty() || filter.isEmpty() || expression.equals(filter),
                "Conflicting route filter and expr");
        return filter.isEmpty() ? expression : filter;
    }
}
