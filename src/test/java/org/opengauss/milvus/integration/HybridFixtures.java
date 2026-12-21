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

import com.google.gson.JsonObject;
import io.milvus.v2.common.ConsistencyLevel;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.HybridSearchReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.response.GetResp;
import io.milvus.v2.service.vector.response.QueryResp;
import io.milvus.v2.service.vector.response.SearchResp;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.vector.request.AnnSearchReq;
import io.milvus.v2.service.vector.request.data.BaseVector;
import io.milvus.v2.service.vector.request.data.EmbeddedText;
import io.milvus.v2.service.vector.request.data.FloatVec;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Shares synthetic independent-dimension and native-text routes between real backend contracts.
 *
 * @since 0.1.0
 */
final class HybridFixtures {
    private HybridFixtures() {}

    static void prepare(Object client, String name) throws Exception {
        ContractSupport.invokeUnwrapped(client, "createCollection", schema(name));
        ContractSupport.invokeUnwrapped(client, "insert",
                InsertReq.builder().collectionName(name).data(rows()).build());
        ContractSupport.invokeUnwrapped(client, "createIndex",
                CreateIndexReq.builder().collectionName(name).indexParams(indexes()).build());
        ContractSupport.invokeUnwrapped(client, "loadCollection",
                LoadCollectionReq.builder().collectionName(name).build());
    }

    static void verifyAsyncReads(Object client, String name, ConsistencyLevel consistency,
            int timeoutSeconds, Map<String, Boolean> checks) throws Exception {
        SearchReq invalid = SearchReq.builder().collectionName(name).annsField("dense_a")
                .data(Collections.singletonList(new FloatVec(Collections.singletonList(1F)))).limit(1).build();
        boolean isRejected = false;
        try {
            await(client, "searchAsync", invalid, timeoutSeconds);
        } catch (java.util.concurrent.ExecutionException expected) {
            isRejected = true;
        }
        checks.put("wrong_dimension_future", isRejected);
        QueryReq queryRequest = QueryReq.builder().collectionName(name)
                .filter("custom_key >= 1").outputFields(Arrays.asList("text", "dense_b")).limit(4).build();
        SearchReq searchRequest = SearchReq.builder().collectionName(name).annsField("dense_a")
                .outputFields(Arrays.asList("text", "dense_a")).limit(4)
                .data(Collections.singletonList(new FloatVec(Arrays.asList(0F, 0F)))).build();
        HybridSearchReq hybridRequest = HybridSearchReq.builder().collectionName(name)
                .outFields(Arrays.asList("text", "dense_b"))
                .searchRequests(routes(false, "")).limit(4).build();
        if (consistency != null) {
            queryRequest.setConsistencyLevel(consistency);
            searchRequest.setConsistencyLevel(consistency);
            hybridRequest.setConsistencyLevel(consistency);
        }
        GetReq getRequest = GetReq.builder().collectionName(name).ids(Arrays.asList(1L, 2L, 3L, 4L))
                .outputFields(Arrays.asList("text", "dense_a")).build();
        GetResp get = requireGetResp(await(client, "getAsync", getRequest, timeoutSeconds));
        GetResp syncGet = requireGetResp(ContractSupport.invokeUnwrapped(client, "get", getRequest));
        checks.put("get_rows", sameRows(syncGet.getQueryResults(), get.getQueryResults()));
        QueryResp query = requireQueryResp(await(client, "queryAsync", queryRequest, timeoutSeconds));
        QueryResp syncQuery = requireQueryResp(ContractSupport.invokeUnwrapped(client, "query", queryRequest));
        checks.put("query_rows", sameRows(syncQuery.getQueryResults(), query.getQueryResults()));
        SearchResp search = requireSearchResp(await(client, "searchAsync", searchRequest, timeoutSeconds));
        SearchResp syncSearch = requireSearchResp(ContractSupport.invokeUnwrapped(client, "search", searchRequest));
        checks.put("search_rows", sameHits(syncSearch, search));
        SearchResp hybrid = requireSearchResp(await(client, "hybridSearchAsync", hybridRequest, timeoutSeconds));
        SearchResp syncHybrid = requireSearchResp(ContractSupport
                .invokeUnwrapped(client, "hybridSearch", hybridRequest));
        checks.put("hybrid_rows", sameHits(syncHybrid, hybrid));
    }

    private static GetResp requireGetResp(Object response) {
        if (!(response instanceof GetResp)) {
            throw new AssertionError("Unexpected GetResp response: " + response);
        }
        return (GetResp) response;
    }

    private static QueryResp requireQueryResp(Object response) {
        if (!(response instanceof QueryResp)) {
            throw new AssertionError("Unexpected QueryResp response: " + response);
        }
        return (QueryResp) response;
    }

    private static SearchResp requireSearchResp(Object response) {
        if (!(response instanceof SearchResp)) {
            throw new AssertionError("Unexpected SearchResp response: " + response);
        }
        return (SearchResp) response;
    }

    private static boolean sameRows(List<QueryResp.QueryResult> expected, List<QueryResp.QueryResult> actual) {
        if (expected.size() != 4 || actual.size() != expected.size()) {
            return false;
        }
        for (int index = 0; index < expected.size(); index++) {
            if (!expected.get(index).getEntity().equals(actual.get(index).getEntity())) {
                return false;
            }
        }
        return true;
    }

    private static boolean sameHits(SearchResp expected, SearchResp actual) {
        if (expected.getSearchResults().size() != 1 || actual.getSearchResults().size() != 1) {
            return false;
        }
        List<SearchResp.SearchResult> before = expected.getSearchResults().get(0);
        List<SearchResp.SearchResult> after = actual.getSearchResults().get(0);
        if (before.size() != 4 || after.size() != before.size()) {
            return false;
        }
        for (int index = 0; index < before.size(); index++) {
            SearchResp.SearchResult left = before.get(index);
            SearchResp.SearchResult right = after.get(index);
            if (!left.getId().equals(right.getId()) || !left.getPrimaryKey().equals(right.getPrimaryKey())
                    || Float.compare(left.getScore(), right.getScore()) != 0
                    || !left.getEntity().equals(right.getEntity())) {
                return false;
            }
        }
        return true;
    }

    private static Object await(Object client, String operation, Object request, int timeoutSeconds)
            throws Exception {
        return ((CompletableFuture<?>) ContractSupport.invokeUnwrapped(client, operation, request))
                .get(timeoutSeconds, TimeUnit.SECONDS);
    }

    static CreateCollectionReq schema(String name) {
        CreateCollectionReq request = FusionCases.legacyTextSchema(name);
        request.getCollectionSchema()
                .addField(
                        AddFieldReq.builder()
                                .fieldName("dense_a")
                                .dataType(DataType.FloatVector)
                                .dimension(2)
                                .build());
        request.getCollectionSchema()
                .addField(
                        AddFieldReq.builder()
                                .fieldName("dense_b")
                                .dataType(DataType.FloatVector)
                                .dimension(3)
                                .build());
        return request;
    }

    static List<JsonObject> rows() {
        List<JsonObject> rows = MultiVectorIT.rows();
        for (JsonObject row : rows) {
            row.addProperty(
                    "text", row.get("custom_key").getAsLong() == 2L ? "database" : "unrelated");
        }
        return rows;
    }

    static List<IndexParam> indexes() {
        return Arrays.asList(
                MultiVectorIT.denseIndex("dense_a"),
                MultiVectorIT.denseIndex("dense_b"),
                IndexParam.builder()
                        .fieldName("sparse")
                        .indexName("sparse")
                        .indexType(IndexParam.IndexType.SPARSE_INVERTED_INDEX)
                        .metricType(IndexParam.MetricType.BM25)
                        .build());
    }

    static List<AnnSearchReq> routes(boolean hasSecondQuery, String filter) {
        List<BaseVector> first = new ArrayList<>();
        first.add(new FloatVec(Arrays.asList(0F, 0F)));
        List<BaseVector> second = new ArrayList<>();
        second.add(new FloatVec(Arrays.asList(0F, 0F, 0F)));
        List<BaseVector> text = new ArrayList<>();
        text.add(new EmbeddedText("database"));
        if (hasSecondQuery) {
            first.add(new FloatVec(Arrays.asList(1F, 0F)));
            second.add(new FloatVec(Arrays.asList(2F, 0F, 0F)));
            text.add(new EmbeddedText("database"));
        }
        return Arrays.asList(
                route("dense_a", first, filter),
                route("dense_b", second, filter),
                route("sparse", text, filter));
    }

    private static AnnSearchReq route(String field, List<BaseVector> vectors, String filter) {
        return AnnSearchReq.builder()
                .vectorFieldName(field)
                .vectors(vectors)
                .limit(4)
                .filter(filter)
                .filterTemplateValues(Collections.singletonMap("key", 99L))
                .build();
    }
}
