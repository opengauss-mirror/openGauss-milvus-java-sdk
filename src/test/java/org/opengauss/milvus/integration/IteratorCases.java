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

import static org.opengauss.milvus.integration.PlanFixture.equal;
import static org.opengauss.milvus.integration.PlanFixture.expected;
import static org.opengauss.milvus.integration.PlanFixture.ids;
import static org.opengauss.milvus.integration.PlanFixture.reject;
import static org.opengauss.milvus.integration.PlanFixture.require;
import static org.opengauss.milvus.integration.PlanFixture.number;

import io.milvus.response.QueryResultsWrapper;
import io.milvus.v2.common.ConsistencyLevel;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.vector.request.QueryIteratorReq;
import io.milvus.v2.service.vector.request.SearchIteratorReqV2;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.SearchResp;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Set;
import java.util.TreeSet;

/**
 * Finite ordinary traversal only; SP03/SP04 remain in their SQL/concurrency tests.
 */
final class IteratorCases {
    private IteratorCases() {
        // Static acceptance cases only.
    }

    static void finite(PlanFixture f) throws Exception {
        try (PlanFixture ignored = f) {
            f.prepare(IndexParam.MetricType.L2);
            QueryIteratorReq request = QueryIteratorReq.builder().collectionName(f.name).expr("id > 0")
                            .outputFields(Arrays.asList("id", "text")).batchSize(2).limit(4)
                            .consistencyLevel(ConsistencyLevel.STRONG).build();
            verifyQueryPages(f, request);
            SearchIteratorReqV2 search = SearchIteratorReqV2.builder().collectionName(f.name).vectorFieldName("v")
                            .vectors(Collections.singletonList(new FloatVec(Arrays.asList(1F, 0F))))
                            .metricType(IndexParam.MetricType.L2).batchSize(2).limit(3)
                            .outputFields(Collections.singletonList("text")).consistencyLevel(ConsistencyLevel.STRONG)
                            .build();
            verifySearchPages(f, search);
            org.opengauss.milvus.iterator.OpenGaussQueryIterator early = f.client.queryIterator(request);
            early.close();
            ids(f.rows("id > 0"), 11L, 12L, 13L, 14L);
            try (org.opengauss.milvus.iterator.OpenGaussQueryIterator empty = f.client.queryIterator(
                    QueryIteratorReq.builder().collectionName(f.name).expr("id < 0").batchSize(2).limit(4).build())) {
                require(empty.next().isEmpty(), "I01 initially empty query");
            }
            for (int size : new int[] {0, 16385}) {
                search.setBatchSize(size);
                reject(() -> f.client.searchIteratorV2(search));
            }
            search.setBatchSize(2);
            search.setVectors(Arrays.asList(new FloatVec(Arrays.asList(1F, 0F)), new FloatVec(Arrays.asList(0F, 1F))));
            reject(() -> f.client.searchIteratorV2(search));
            for (int size : new int[] {0, 16385}) {
                reject(
                        () ->
                                f.client.queryIterator(QueryIteratorReq.builder().collectionName(f.name).expr("id > 0")
                                                .batchSize(size).limit(4).build()));
            }
        }
    }

    static void verifyQueryPages(PlanFixture f, QueryIteratorReq request) throws Exception {
        org.opengauss.milvus.iterator.OpenGaussQueryIterator iterator = f.client.queryIterator(request);
        Set<Long> keys = new TreeSet<>();
        try {
            for (int size : new int[] {2, 2, 0}) {
                List<QueryResultsWrapper.RowRecord> page = iterator.next();
                equal(size, page.size(), "query page");
                for (QueryResultsWrapper.RowRecord row : page) {
                    require(keys.add(number(row.get("id")).longValue()), "query duplicate");
                    equal(expected(number(row.get("id")).longValue(), "text"),
                            row.get("text"),
                            "query projection");
                }
            }
            equal(new TreeSet<>(Arrays.asList(11L, 12L, 13L, 14L)), keys, "iterator keys");
        } finally {
            iterator.close();
        }
    }

    static void verifySearchPages(PlanFixture f, SearchIteratorReqV2 search) throws Exception {
        org.opengauss.milvus.iterator.OpenGaussSearchIterator searchIterator = f.client.searchIteratorV2(search);
        int rank = 0;
        long[] expected = {11, 12, 13};
        double[] scores = {0, 2, 4};
        try {
            for (int size : new int[] {2, 1, 0}) {
                List<SearchResp.SearchResult> page = searchIterator.next();
                equal(size, page.size(), "search page");
                for (SearchResp.SearchResult hit : page) {
                    equal(expected[rank], number(hit.getId()).longValue(), "iterator rank");
                    require(Math.abs(scores[rank] - hit.getScore()) <= 1e-5, "iterator score");
                    equal(expected(number(hit.getId()).longValue(), "text"),
                            hit.getEntity().get("text"),
                            "iterator projection");
                    rank++;
                }
            }
        } finally {
            searchIterator.close();
        }
    }
}
