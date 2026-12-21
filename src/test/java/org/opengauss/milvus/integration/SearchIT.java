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
import static org.junit.Assert.assertTrue;

import com.google.gson.JsonObject;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.SearchResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.schema.SchemaTest;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Independent math checks for exact search and per-query result groups.
 *
 * @since 0.1.0
 */
public class SearchIT {
    @Test
    public void metricsMatchIndependentMathAndDeclaredPrimaryName() throws Exception {
        String name = "search_projection";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            prepare(client, name, IndexParam.MetricType.L2);
            client.insert(InsertReq.builder().collectionName(name).data(exactRows("first")).build());
            SearchResp.SearchResult hit = client.search(exactSearch(name, IndexParam.MetricType.L2, false))
                    .getSearchResults().get(0).get(0);
            assertEquals("custom_key", hit.getPrimaryKey());
            assertEquals(2L, hit.getId());
            assertEquals("second", hit.getEntity().get("title"));
            assertEquals(Arrays.asList(1.0F, 0.0F), hit.getEntity().get("embedding"));
        }
    }

    static List<JsonObject> exactRows(String firstTitle) {
        return Arrays.asList(row(1, firstTitle, "[3,4]"),
                row(2, "second", "[1,0]"), row(3, "third", "[-2,1]"));
    }

    static SearchReq exactSearch(String name, IndexParam.MetricType metric, boolean hasExplicitMetric) {
        float[] query = metric == IndexParam.MetricType.L2 ? new float[] {0, 0}
                : metric == IndexParam.MetricType.IP ? new float[] {1, 0} : new float[] {0, 1};
        SearchReq request = SearchReq.builder().collectionName(name)
                .data(Collections.singletonList(new FloatVec(query))).limit(3)
                .outputFields(Arrays.asList("custom_key", "title", "embedding")).build();
        if (hasExplicitMetric) {
            request.setAnnsField("embedding");
            request.setMetricType(metric);
        }
        return request;
    }

    static java.util.Map<String, Boolean> verifyMetric(IndexParam.MetricType metric,
            List<SearchResp.SearchResult> hits, boolean hasInclusiveTolerance) {
        long[] keys = metric == IndexParam.MetricType.L2 ? new long[] {2, 3, 1}
                : metric == IndexParam.MetricType.IP ? new long[] {1, 2, 3} : new long[] {1, 3, 2};
        double[] scores = metric == IndexParam.MetricType.L2 ? new double[] {1, 5, 25}
                : metric == IndexParam.MetricType.IP ? new double[] {3, 1, -2}
                : new double[] {0.8, 1 / Math.sqrt(5), 0};
        boolean isOrdered = hits.size() == 3;
        boolean isScored = isOrdered;
        boolean isProjected = isOrdered;
        for (int i = 0; i < hits.size() && i < 3; i++) {
            SearchResp.SearchResult hit = hits.get(i);
            isOrdered &= Long.valueOf(keys[i]).equals(hit.getId());
            double error = Math.abs(hit.getScore() - scores[i]);
            isScored &= hasInclusiveTolerance ? error <= 1e-5 : error < 1e-5;
            isProjected &= "custom_key".equals(hit.getPrimaryKey()) && hit.getEntity().size() == 3;
        }
        java.util.Map<String, Boolean> checks = new java.util.LinkedHashMap<>();
        checks.put("order", isOrdered);
        checks.put("scores", isScored);
        checks.put("projection", isProjected);
        return checks;
    }

    @Test
    public void batchesEmptyCollectionsAndPhysicalWindowsKeepTheirPositions() throws Exception {
        String name = "search_window";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            prepare(client, name, IndexParam.MetricType.L2);
            SearchReq request =
                    SearchReq.builder()
                            .collectionName(name)
                            .data(
                                    Arrays.asList(
                                            new FloatVec(new float[] {0, 0}),
                                            new FloatVec(new float[] {9, 0})))
                            .limit(2)
                            .build();
            SearchResp empty = client.search(request);
            assertEquals(2, empty.getSearchResults().size());
            assertTrue(empty.getSearchResults().get(0).isEmpty());
            client.insert(
                    InsertReq.builder()
                            .collectionName(name)
                            .data(
                                    Arrays.asList(
                                            row(7, "near", "[1,0]"),
                                            row(7, "far", "[2,0]"),
                                            row(8, "other", "[9,0]")))
                            .build());
            SearchResp result = client.search(request);
            assertEquals(1, result.getSearchResults().get(0).size());
            assertEquals(7L, result.getSearchResults().get(0).get(0).getId());
            assertEquals(8L, result.getSearchResults().get(1).get(0).getId());
        }
    }

    /**
     * Prepares an explicit exact-search collection.
     *
     * @param client the connected client
     * @param name the logical resource name or configuration key
     * @param metric the exact vector metric
     */
    public static void prepare(
            OpenGaussMilvusClient client, String name, IndexParam.MetricType metric) {
        client.createCollection(SchemaTest.request(name, DataType.Int64, false));
        client.createIndex(
                CreateIndexReq.builder()
                        .collectionName(name)
                        .indexParams(
                                Collections.singletonList(
                                        IndexParam.builder()
                                                .fieldName("embedding")
                                                .indexType(IndexParam.IndexType.FLAT)
                                                .metricType(metric)
                                                .build()))
                        .build());
        client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
    }

    /**
     * Builds one synthetic row with an explicit vector.
     *
     * @param key the original logical primary-key value
     * @param title the required synthetic text field
     * @param vector the synthetic vector values
     * @return a new synthetic JSON row
     */
    public static JsonObject row(long key, String title, String vector) {
        JsonObject result = InsertIT.row(key, title);
        result.add("embedding", com.google.gson.JsonParser.parseString(vector));
        return result;
    }
}
