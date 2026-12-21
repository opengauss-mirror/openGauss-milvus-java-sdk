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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import io.milvus.v2.service.vector.request.AnnSearchReq;
import io.milvus.v2.service.vector.request.HybridSearchReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.request.ranker.RRFRanker;
import io.milvus.v2.service.vector.response.SearchResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.ranking.RankerSpec;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Collectors;

/**
 * Verifies candidate identity fusion, finite scores and empty query positions independently of SQL.
 *
 * @since 0.1.0
 */
public class HybridFusionTest {
    @Test
    public void reciprocalRanksMergeByKeyAndRetainTheFirstRouteEntity() throws Exception {
        HybridSearchReq request = request().ranker(RRFRanker.builder().k(10).build()).build();
        SearchResp first =
                response(Arrays.asList(hit(1L, 0F, "a1"), hit(2L, 1F, "a2"), hit(3L, 4F, "a3")));
        SearchResp second = response(Arrays.asList(hit(2L, 0F, "b2"), hit(4L, 1F, "b4")));
        List<SearchResp.SearchResult> result =
                fuse(request, Arrays.asList(first, second), Arrays.asList(Metric.L2, Metric.L2))
                        .getSearchResults()
                        .get(0);
        assertEquals(2L, result.get(0).getId());
        assertEquals(0.174242424D, result.get(0).getScore().doubleValue(), 0.0000001D);
        assertEquals("a2", result.get(0).getEntity().get("title"));
        assertEquals(1F, first.getSearchResults().get(0).get(1).getScore(), 0F);
    }

    @Test
    public void reciprocalRankTiesOrderInt64KeysNumericallyBeforeLimit() throws Exception {
        assertEquals(Arrays.asList(2L, 10L), tiedIds(10L, 2L, 2));
        assertEquals(Arrays.asList(2L, 10L), tiedIds(2L, 10L, 2));
        assertEquals(Collections.singletonList(2L), tiedIds(10L, 2L, 1));
        assertEquals(Collections.singletonList(2L), tiedIds(2L, 10L, 1));
        assertEquals(Arrays.asList(-10L, -2L), tiedIds(-2L, -10L, 2));
    }

    @Test
    public void reciprocalRankTiesOrderVarCharKeysLexically() throws Exception {
        assertEquals(Arrays.asList("10", "2"), tiedIds("2", "10", 2));
    }

    private static List<Object> tiedIds(Object first, Object second, int limit) throws Exception {
        HybridSearchReq request = request().ranker(RRFRanker.builder().k(10).build()).limit(limit).build();
        SearchResp left = response(Collections.singletonList(hit(first, 0F, "left")));
        SearchResp right = response(Collections.singletonList(hit(second, 0F, "right")));
        return fuse(request, Arrays.asList(left, right), Arrays.asList(Metric.L2, Metric.L2))
                .getSearchResults().get(0).stream()
                .map(SearchResp.SearchResult::getId)
                .collect(Collectors.toList());
    }

    @Test
    public void rawDistanceOrderingPrecedesOffsetAndFinalRounding() throws Exception {
        HybridSearchReq request =
                request()
                        .ranker(rawWeights("[0.2,0.8]"))
                        .offset(1)
                        .limit(1)
                        .roundDecimal(1)
                        .build();
        SearchResp first =
                response(
                        Arrays.asList(
                                hit(1L, 0F, "a1"),
                                hit(2L, 1F, "a2"),
                                hit(3L, 4F, "a3"),
                                hit(4L, 9F, "a4")));
        SearchResp second =
                response(
                        Arrays.asList(
                                hit(4L, 0F, "b4"),
                                hit(3L, 1F, "b3"),
                                hit(2L, 4F, "b2"),
                                hit(1L, 9F, "b1")));
        List<SearchResp.SearchResult> result =
                fuse(request, Arrays.asList(first, second), Arrays.asList(Metric.L2, Metric.L2))
                        .getSearchResults()
                        .get(0);
        assertEquals(1, result.size());
        assertEquals(4L, result.get(0).getId());
        assertEquals(1.8F, result.get(0).getScore(), 0.00001F);
    }

    @Test
    public void emptyQueryPositionsRemainIndependentAcrossEveryRoute() throws Exception {
        HybridSearchReq request = request().build();
        for (AnnSearchReq route : request.getSearchRequests()) {
            route.setVectors(
                    Arrays.asList(
                            new FloatVec(Collections.singletonList(0F)),
                            new FloatVec(Collections.singletonList(1F))));
        }
        SearchResp route =
                SearchResp.builder()
                        .searchResults(
                                Arrays.asList(
                                        Collections.emptyList(),
                                        Collections.singletonList(hit(2L, 1F, "second"))))
                        .build();
        SearchResp result =
                fuse(request, Arrays.asList(route, route), Arrays.asList(Metric.L2, Metric.L2));
        assertEquals(2, result.getSearchResults().size());
        assertTrue(result.getSearchResults().get(0).isEmpty());
        assertEquals(2L, result.getSearchResults().get(1).get(0).getId());
    }

    @Test
    public void overflowAndBudgetFailureRejectTheWholeResult() {
        HybridSearchReq request =
                request()
                        .ranker(rawWeights("[1,1]"))
                        .build();
        SearchResp large = response(Collections.singletonList(hit(1L, Float.MAX_VALUE, "large")));
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        fuse(
                                request,
                                Arrays.asList(large, large),
                                Arrays.asList(Metric.IP, Metric.IP)));
        HybridFusion fusion =
                new HybridFusion(
                        HybridRequest.from(request),
                        RankerSpec.from(request, Arrays.asList(Metric.IP, Metric.IP)));
        AtomicInteger checks = new AtomicInteger();
        assertThrows(
                java.sql.SQLTimeoutException.class,
                () ->
                        fusion.fuse(
                                Arrays.asList(large, large),
                                () -> {
                                    if (checks.incrementAndGet() >= 2) {
                                        throw new java.sql.SQLTimeoutException(
                                                "Synthetic pure-fusion budget", "HYT00");
                                    }
                                }));
    }

    private static io.milvus.v2.service.collection.request.CreateCollectionReq.Function rawWeights(
            String weights) {
        return io.milvus.v2.service.collection.request.CreateCollectionReq.Function.builder()
                .functionType(io.milvus.common.clientenum.FunctionType.RERANK)
                .param("reranker", "weighted").param("weights", weights)
                .param("norm_score", "false").build();
    }

    private static SearchResp fuse(
            HybridSearchReq request, List<SearchResp> routes, List<Metric> metrics)
            throws Exception {
        return new HybridFusion(HybridRequest.from(request), RankerSpec.from(request, metrics))
                .fuse(routes, () -> {});
    }

    private static HybridSearchReq.HybridSearchReqBuilder request() {
        AnnSearchReq left =
                AnnSearchReq.builder()
                        .vectorFieldName("left")
                        .limit(4)
                        .vectors(
                                Collections.singletonList(
                                        new FloatVec(Collections.singletonList(0F))))
                        .build();
        AnnSearchReq right =
                AnnSearchReq.builder()
                        .vectorFieldName("right")
                        .limit(4)
                        .vectors(
                                Collections.singletonList(
                                        new FloatVec(Collections.singletonList(0F))))
                        .build();
        return HybridSearchReq.builder()
                .collectionName("pure_fusion")
                .searchRequests(Arrays.asList(left, right))
                .limit(2);
    }

    private static SearchResp response(List<SearchResp.SearchResult> hits) {
        return SearchResp.builder().searchResults(Collections.singletonList(hits)).build();
    }

    private static SearchResp.SearchResult hit(Object key, float score, String title) {
        return SearchResp.SearchResult.builder()
                .id(key)
                .score(score)
                .primaryKey("key")
                .entity(Collections.singletonMap("title", title))
                .build();
    }
}
