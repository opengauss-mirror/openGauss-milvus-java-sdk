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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import io.milvus.common.clientenum.FunctionType;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.vector.request.FunctionScore;
import io.milvus.v2.service.vector.request.HybridSearchReq;
import io.milvus.v2.service.vector.request.ranker.RRFRanker;
import io.milvus.v2.service.vector.request.ranker.WeightedRanker;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.ranking.RankerSpec;
import org.opengauss.milvus.vector.Metric;

import java.util.Arrays;
import java.util.Collections;

/**
 * Pins independently observed Milvus3.0.2 ranking defaults and explicit normalization forms.
 *
 * @since 0.1.0
 */
public class RankerSpecTest {
    @Test
    public void omittedAndTypedRrfUseOneBasedRanksAndValidatedConstants() {
        RankerSpec defaults =
                RankerSpec.from(
                        HybridSearchReq.builder().build(), Collections.singletonList(Metric.L2));
        assertTrue(defaults.isDescending());
        assertEquals(0.0163934426D, defaults.contribution(0, 1, 99F), 0.00000001D);
        RankerSpec explicit =
                RankerSpec.from(
                        HybridSearchReq.builder().ranker(RRFRanker.builder().k(10).build()).build(),
                        Arrays.asList(Metric.L2, Metric.BM25));
        assertEquals(0.0833333333D, explicit.contribution(0, 2, 99F), 0.00000001D);
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        RankerSpec.from(
                                HybridSearchReq.builder()
                                        .ranker(RRFRanker.builder().k(0).build())
                                        .build(),
                                Collections.singletonList(Metric.L2)));
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        RankerSpec.from(
                                HybridSearchReq.builder()
                                        .ranker(RRFRanker.builder().k(16384).build())
                                        .build(),
                                Collections.singletonList(Metric.L2)));
    }

    @Test
    public void defaultWeightedScoresNormalizeEachMetricAndSortDescending() {
        RankerSpec mixed =
                RankerSpec.from(
                        weighted(Arrays.asList(0.5F, 0.5F)), Arrays.asList(Metric.L2, Metric.BM25));
        assertTrue(mixed.isDescending());
        assertEquals(0.25D, mixed.contribution(0, 1, 1F), 0.00000001D);
        assertEquals(Math.atan(2D) / Math.PI, mixed.contribution(1, 1, 2F), 0.00000001D);
        RankerSpec distances =
                RankerSpec.from(
                        weighted(Arrays.asList(0.5F, 0.5F)), Arrays.asList(Metric.L2, Metric.L2));
        assertTrue(distances.isDescending());
        assertEquals(0.5D * (1D - 2D * Math.atan(9D) / Math.PI),
                distances.contribution(0, 1, 9F), 0.00000001D);
        RankerSpec similarities =
                RankerSpec.from(
                        weighted(Arrays.asList(0.5F, 0.5F)), Arrays.asList(Metric.IP, Metric.BM25));
        assertTrue(similarities.isDescending());
        assertEquals(0.5D * (0.5D - Math.atan(2D) / Math.PI),
                similarities.contribution(0, 1, -2F), 0.00000001D);
    }

    @Test
    public void explicitNormalizedFunctionAndFunctionScoreMatchTheSameMath() {
        CreateCollectionReq.Function function = normalized();
        RankerSpec direct =
                RankerSpec.from(
                        HybridSearchReq.builder().ranker(function).build(),
                        Arrays.asList(Metric.L2, Metric.BM25));
        RankerSpec scored =
                RankerSpec.from(
                        HybridSearchReq.builder()
                                .functionScore(
                                        FunctionScore.builder()
                                                .functions(Collections.singletonList(normalized()))
                                                .params(Collections.emptyMap())
                                                .build())
                                .build(),
                        Arrays.asList(Metric.L2, Metric.BM25));
        assertTrue(direct.isDescending());
        assertEquals(0.25D, direct.contribution(0, 1, 1F), 0.00000001D);
        assertEquals(0.25D, direct.contribution(1, 1, 1F), 0.00000001D);
        assertEquals(direct.contribution(1, 1, 3F), scored.contribution(1, 1, 3F), 0D);
    }

    @Test
    public void invalidWeightCountsValuesAndConflictingFormsAreRejected() {
        java.util.List<HybridSearchReq> invalidRequests =
                Arrays.asList(
                        weighted(Arrays.asList(0.5F)),
                        weighted(Arrays.asList(-0.1F, 0.5F)),
                        weighted(Arrays.asList(Float.NaN, 0.5F)),
                        weighted(Arrays.asList(1.1F, 0.5F)));
        for (HybridSearchReq request : invalidRequests) {
            assertThrows(
                    OpenGaussMilvusException.class,
                    () -> RankerSpec.from(request, Arrays.asList(Metric.L2, Metric.BM25)));
        }
        HybridSearchReq conflicting =
                HybridSearchReq.builder()
                        .ranker(normalized())
                        .functionScore(
                                FunctionScore.builder()
                                        .functions(Collections.singletonList(normalized()))
                                        .build())
                        .build();
        assertThrows(
                OpenGaussMilvusException.class,
                () -> RankerSpec.from(conflicting, Arrays.asList(Metric.L2, Metric.BM25)));
    }

    @Test
    public void zeroWeightsStayZeroAndReturnedScoresMustBeFinite() {
        RankerSpec zeros =
                RankerSpec.from(
                        weighted(Arrays.asList(0F, 0F)), Arrays.asList(Metric.L2, Metric.BM25));
        assertEquals(0D, zeros.contribution(0, 1, 10F), 0D);
        assertEquals(0D, zeros.contribution(1, 1, 20F), 0D);
        assertThrows(
                OpenGaussMilvusException.class,
                () -> zeros.contribution(0, 1, Float.POSITIVE_INFINITY));
        CreateCollectionReq.Function unknown = normalized();
        unknown.getParams().put("unexpected", "true");
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        RankerSpec.from(
                                HybridSearchReq.builder().ranker(unknown).build(),
                                Arrays.asList(Metric.L2, Metric.BM25)));
    }

    @Test
    public void functionNormalizationDefaultsTrueAndExplicitFalseRemainsRaw() {
        CreateCollectionReq.Function function = normalized();
        function.getParams().remove("norm_score");
        HybridSearchReq request = HybridSearchReq.builder().ranker(function).build();
        RankerSpec defaults = RankerSpec.from(request, Arrays.asList(Metric.L2, Metric.L2));
        assertTrue(defaults.isDescending());
        assertEquals(0.5D * (1D - 2D * Math.atan(0.25D) / Math.PI),
                defaults.contribution(0, 1, 0.25F), 0.00000001D);
        function.getParams().put("norm_score", "false");
        RankerSpec raw = RankerSpec.from(request, Arrays.asList(Metric.L2, Metric.L2));
        assertFalse(raw.isDescending());
        assertEquals(4.5D, raw.contribution(0, 1, 9F), 0D);
    }

    @Test
    public void loggedRrfUsesCurrentKWithoutRewritingCachedParams() {
        RRFRanker ranker = RRFRanker.builder().k(60).build();
        ranker.toString();
        java.util.Map<String, String> cached = new java.util.HashMap<>(ranker.getParams());
        ranker.setK(20);
        RankerSpec plan = RankerSpec.from(HybridSearchReq.builder().ranker(ranker).build(),
                Collections.singletonList(Metric.IP));
        assertEquals(1D / 21D, plan.contribution(0, 1, 1F), 0D);
        assertEquals(cached, rawParameters(ranker));
    }

    @Test
    public void loggedWeightedUsesCurrentWeightsWithoutRewritingCachedParams() {
        WeightedRanker ranker = WeightedRanker.builder().weights(Arrays.asList(0.5F, 0.5F)).build();
        ranker.toString();
        java.util.Map<String, String> cached = new java.util.HashMap<>(ranker.getParams());
        ranker.getWeights().set(0, 1F);
        RankerSpec plan = RankerSpec.from(HybridSearchReq.builder().ranker(ranker).build(),
                Arrays.asList(Metric.IP, Metric.IP));
        assertEquals(0.75D, plan.contribution(0, 1, 1F), 0D);
        assertEquals(cached, rawParameters(ranker));
    }

    private static Object rawParameters(CreateCollectionReq.Function ranker) {
        try {
            java.lang.reflect.Field field = CreateCollectionReq.Function.class.getDeclaredField("params");
            field.setAccessible(true);
            return field.get(ranker);
        } catch (ReflectiveOperationException failure) {
            throw new AssertionError(failure);
        }
    }

    private static CreateCollectionReq.Function normalized() {
        return CreateCollectionReq.Function.builder()
                .functionType(FunctionType.RERANK)
                .param("reranker", "weighted")
                .param("weights", "[0.5,0.5]")
                .param("norm_score", "true")
                .build();
    }

    private static HybridSearchReq weighted(java.util.List<Float> values) {
        return HybridSearchReq.builder()
                .ranker(WeightedRanker.builder().weights(values).build())
                .build();
    }
}
