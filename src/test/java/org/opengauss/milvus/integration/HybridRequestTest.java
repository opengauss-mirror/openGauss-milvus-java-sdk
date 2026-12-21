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
import static org.junit.Assert.assertThrows;

import com.google.gson.Gson;

import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.vector.request.AnnSearchReq;
import io.milvus.v2.service.vector.request.HybridSearchReq;
import io.milvus.v2.service.vector.request.SearchReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.vector.HybridRequest;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Validates official hybrid aliases, per-route parameters and aggregate resource budgets.
 *
 * @since 0.1.0
 */
public class HybridRequestTest {
    @Test
    public void nestedRouteOptionsAndTopLevelProjectionAreCopiedWithoutMutation() {
        List<AnnSearchReq> routes = HybridFixtures.routes(false, "custom_key == {key}");
        routes.get(0).setParams("{\"metric_type\":\"L2\",\"params\":{\"ef\":64}}");
        HybridSearchReq original =
                HybridSearchReq.builder()
                        .collectionName("hybrid_request")
                        .databaseName("work")
                        .partitionNames(Collections.singletonList("active"))
                        .searchRequests(routes)
                        .limit(5)
                        .offset(2)
                        .roundDecimal(2)
                        .outFields(Collections.singletonList("text"))
                        .build();
        String before = new Gson().toJson(original);
        HybridRequest parsed = HybridRequest.from(original);
        assertEquals(before, new Gson().toJson(original));
        SearchReq first = parsed.routes().get(0);
        assertEquals("work", first.getDatabaseName());
        assertEquals("custom_key == {key}", first.getFilter());
        assertEquals(IndexParam.MetricType.L2, first.getMetricType());
        assertEquals("64", first.getSearchParams().get("ef"));
        assertEquals(Collections.singletonList("text"), first.getOutputFields());
        assertEquals(4L, first.getLimit());
        assertEquals(5, parsed.limit());
        assertEquals(2, parsed.offset());
        assertEquals(2, parsed.roundDecimal());
    }

    @Test
    public void conflictingAliasesUnknownOptionsAndDuplicateJsonKeysAreRejected() {
        List<String> invalidParameters =
                Arrays.asList(
                        "{\"ef\":64,\"unknown\":1}",
                        "{\"ef\":64,\"ef\":32}",
                        "{\"ef\":64,\"params\":{\"ef\":32}}",
                        "[]");
        for (String parameters : invalidParameters) {
            HybridSearchReq request = request();
            request.getSearchRequests().get(0).setParams(parameters);
            assertThrows(OpenGaussMilvusException.class, () -> HybridRequest.from(request));
        }
        HybridSearchReq conflict = request();
        conflict.getSearchRequests().get(0).setMetricType(IndexParam.MetricType.IP);
        conflict.getSearchRequests().get(0).setParams("{\"metric_type\":\"L2\"}");
        assertThrows(OpenGaussMilvusException.class, () -> HybridRequest.from(conflict));
    }

    @Test
    public void queryCountsAndAggregateCandidatesAreBoundedBeforeSql() {
        HybridSearchReq mismatch = request();
        mismatch.getSearchRequests()
                .get(1)
                .setVectors(HybridFixtures.routes(true, "").get(1).getVectors());
        assertThrows(OpenGaussMilvusException.class, () -> HybridRequest.from(mismatch));
        HybridSearchReq tooLarge = request();
        tooLarge.getSearchRequests().get(0).setLimit(16384);
        assertThrows(OpenGaussMilvusException.class, () -> HybridRequest.from(tooLarge));
        HybridSearchReq unsupported = request();
        unsupported.setGroupByFieldName("text");
        assertThrows(OpenGaussMilvusException.class, () -> HybridRequest.from(unsupported));
    }

    private static HybridSearchReq request() {
        return HybridSearchReq.builder()
                .collectionName("hybrid_request")
                .searchRequests(HybridFixtures.routes(false, ""))
                .limit(3)
                .build();
    }
}
