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

import io.milvus.v2.service.vector.response.SearchResp;

import org.opengauss.milvus.ranking.RankerSpec;
import org.opengauss.milvus.schema.Checks;

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Fuses route candidates by logical primary key before final ordering, pagination and rounding.
 *
 * @since 0.1.0
 */
final class HybridFusion {
    private final HybridRequest request;
    private final RankerSpec ranker;

    HybridFusion(HybridRequest request, RankerSpec ranker) {
        this.request = request;
        this.ranker = ranker;
    }

    SearchResp fuse(List<SearchResp> routes, Budget budget) throws SQLException {
        int queries = request.routes().get(0).getData().size();
        List<List<SearchResp.SearchResult>> batches = new ArrayList<>();
        for (int query = 0; query < queries; query++) {
            budget.check();
            Map<Object, Candidate> combined = new LinkedHashMap<>();
            for (int route = 0; route < routes.size(); route++) {
                collect(combined, routes.get(route).getSearchResults().get(query), route, budget);
            }
            batches.add(select(combined, budget));
        }
        return SearchResp.builder().searchResults(batches).build();
    }

    private void collect(
            Map<Object, Candidate> combined,
            List<SearchResp.SearchResult> hits,
            int route,
            Budget budget)
            throws SQLException {
        int position = 0;
        for (SearchResp.SearchResult hit : hits) {
            budget.check();
            Candidate candidate = combined.computeIfAbsent(hit.getId(), key -> new Candidate(hit));
            candidate.score =
                    Double.sum(
                            candidate.score,
                            ranker.contribution(route, ++position, hit.getScore()));
            Checks.require(Double.isFinite(candidate.score), "Hybrid fused score is not finite");
        }
    }

    private List<SearchResp.SearchResult> select(Map<Object, Candidate> combined, Budget budget)
            throws SQLException {
        List<Candidate> ordered = new ArrayList<>(combined.values());
        Comparator<Candidate> order = Comparator.comparingDouble(value -> value.score);
        if (ranker.isDescending()) {
            order = order.reversed();
        }
        ordered.sort(order.thenComparing(HybridFusion::compareIds));
        int start = Math.min(request.offset(), ordered.size());
        int end = Math.min(ordered.size(), start + request.limit());
        List<SearchResp.SearchResult> result = new ArrayList<>();
        for (Candidate candidate : ordered.subList(start, end)) {
            budget.check();
            result.add(
                    SearchResp.SearchResult.builder()
                            .id(candidate.id)
                            .primaryKey(candidate.primary)
                            .score(score(candidate.score))
                            .entity(new LinkedHashMap<>(candidate.entity))
                            .build());
        }
        return result;
    }

    private static int compareIds(Candidate left, Candidate right) {
        if (left.id instanceof Number && right.id instanceof Number) {
            return Long.compare(((Number) left.id).longValue(), ((Number) right.id).longValue());
        }
        return left.id.toString().compareTo(right.id.toString());
    }

    private float score(double value) {
        Checks.require(
                Double.isFinite(value) && Float.isFinite((float) value),
                "Hybrid score exceeds the public Float range");
        float result =
                request.roundDecimal() < 0
                        ? (float) value
                        : BigDecimal.valueOf(value)
                                .setScale(request.roundDecimal(), RoundingMode.HALF_UP)
                                .floatValue();
        Checks.require(
                Float.isFinite(result), "Rounded hybrid score exceeds the public Float range");
        return result;
    }

    private static final class Candidate {
        private final Object id;
        private final String primary;
        private final Map<String, Object> entity;
        private double score;

        private Candidate(SearchResp.SearchResult source) {
            id = source.getId();
            primary = source.getPrimaryKey();
            entity = new LinkedHashMap<>(source.getEntity());
        }
    }

    @FunctionalInterface
    interface Budget {
        /**
         * Checks the remaining shared request budget.
         *
         * @throws SQLException when execution must stop
         */
        void check() throws SQLException;
    }
}
