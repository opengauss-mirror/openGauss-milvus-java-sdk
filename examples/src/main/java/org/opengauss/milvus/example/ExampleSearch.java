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

package org.opengauss.milvus.example;

import com.google.gson.Gson;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import io.milvus.common.utils.Float16Utils;
import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.SearchIteratorReqV2;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.BFloat16Vec;
import io.milvus.v2.service.vector.request.data.BaseVector;
import io.milvus.v2.service.vector.request.data.BinaryVec;
import io.milvus.v2.service.vector.request.data.Float16Vec;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.request.data.SparseFloatVec;
import io.milvus.v2.service.vector.response.SearchResp;

import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.iterator.OpenGaussSearchIterator;

import java.math.BigDecimal;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.SortedMap;
import java.util.TreeMap;

/**
 * Demonstrates dense (L2/IP/COSINE), Float16/BFloat16, Binary (HAMMING/JACCARD),
 * Sparse (IP) vector search, range/group/rounding options, and OpenGaussSearchIterator.
 *
 * @since 0.1.0
 */
public final class ExampleSearch {
    private ExampleSearch() {
    }

    /**
     * Runs dense, low-precision, binary, sparse, advanced search, and search iterator demos.
     *
     * @param arguments unused command-line arguments
     */
    public static void main(String[] arguments) {
        verifyDenseRangeGroupAndIterator();
        verifyLowPrecision(DataType.Float16Vector);
        verifyLowPrecision(DataType.BFloat16Vector);
        verifyBinary(IndexParam.MetricType.HAMMING, 1D);
        verifyBinary(IndexParam.MetricType.JACCARD, 0.5D);
        verifySparse();
        ExampleSupport.output("Dense, FP16/BF16, Binary, Sparse, range/group and SearchIterator: OK");
    }

    private static void verifyDenseRangeGroupAndIterator() {
        String name = ExampleSupport.name("search_dense");
        try (ExampleSupport.Fixture fixture = ExampleSupport.fixture(
                name, ExampleSupport.collection(name, DataType.Int64, false, IndexParam.MetricType.L2))) {
            OpenGaussMilvusClient client = fixture.client;
            ExampleSupport.insertRows(client, name,
                    ExampleSupport.row(1L, "A", "[0,1]"),
                    ExampleSupport.row(2L, "A", "[1,1]"),
                    ExampleSupport.row(3L, "B", "[2,1]"),
                    ExampleSupport.row(4L, "C", "[3,1]"));
            Map<String, Object> range = new LinkedHashMap<>();
            range.put("radius", 5);
            range.put("range_filter", 1);
            SearchResp ranged = client.search(SearchReq.builder().collectionName(name)
                    .data(Arrays.asList(
                            new FloatVec(Arrays.asList(0F, 1F)),
                            new FloatVec(Arrays.asList(100F, 1F))))
                    .searchParams(range).limit(4).build());
            ExampleSupport.require(ranged.getSearchResults().size() == 2
                    && ranged.getSearchResults().get(1).isEmpty(), "Range preserves empty query group");

            SearchResp grouped = client.search(SearchReq.builder().collectionName(name)
                    .data(Collections.singletonList(new FloatVec(Arrays.asList(0.25F, 1F))))
                    .groupByFieldName("title").groupSize(1).strictGroupSize(true)
                    .roundDecimal(2).outputFields(Collections.singletonList("title")).limit(3).build());
            ExampleSupport.require(grouped.getSearchResults().get(0).size() == 3, "3 distinct groups returned");
            verifySearchIterator(client, name);
        }
    }

    private static void verifySearchIterator(OpenGaussMilvusClient client, String name) {
        int seen = 0;
        try (OpenGaussSearchIterator iterator = client.searchIteratorV2(SearchIteratorReqV2.builder()
                .collectionName(name)
                .vectors(Collections.singletonList(new FloatVec(Arrays.asList(0F, 1F))))
                .limit(3).batchSize(2).outputFields(Collections.singletonList("title")).build())) {
            while (true) {
                List<SearchResp.SearchResult> page = iterator.next();
                if (page.isEmpty()) {
                    break;
                }
                seen += page.size();
            }
        }
        ExampleSupport.require(seen == 3, "SearchIterator yields bounded 3 hits");
    }

    private static void verifyLowPrecision(DataType type) {
        String name = ExampleSupport.name("low_prec");
        CreateCollectionReq req = ExampleSupport.collection(
                name, DataType.Int64, false, IndexParam.MetricType.L2);
        req.getCollectionSchema().getFieldSchemaList().get(2).setDataType(type);
        try (ExampleSupport.Fixture fixture = ExampleSupport.fixture(name, req)) {
            OpenGaussMilvusClient client = fixture.client;
            ByteBuffer bytes = type == DataType.Float16Vector
                    ? Float16Utils.f32VectorToFp16Buffer(Arrays.asList(3F, 4F))
                    : Float16Utils.f32VectorToBf16Buffer(Arrays.asList(3F, 4F));
            JsonObject row = ExampleSupport.row(1L, "half", "[3,4]");
            row.add("embedding", new Gson().toJsonTree(bytes.array()));
            ExampleSupport.insertRows(client, name, row);
            BaseVector query = type == DataType.Float16Vector
                    ? new Float16Vec(Arrays.asList(0F, 0F))
                    : new BFloat16Vec(Arrays.asList(0F, 0F));
            float score = client.search(SearchReq.builder().collectionName(name)
                    .data(Collections.singletonList(query)).limit(1).build())
                    .getSearchResults().get(0).get(0).getScore();
            BigDecimal diff = BigDecimal.valueOf(score).subtract(BigDecimal.valueOf(25L)).abs();
            ExampleSupport.require(diff.compareTo(new BigDecimal("0.001")) < 0,
                    "Low-precision L2 score matches");
        }
    }

    private static void verifyBinary(IndexParam.MetricType metric, double expected) {
        String name = ExampleSupport.name("binary");
        CreateCollectionReq req = ExampleSupport.collection(name, DataType.Int64, false, null);
        req.getCollectionSchema().getFieldSchemaList().get(2).setDataType(DataType.BinaryVector);
        req.getCollectionSchema().getFieldSchemaList().get(2).setDimension(16);
        req.setIndexParams(Collections.singletonList(IndexParam.builder()
                .fieldName("embedding").indexType(IndexParam.IndexType.BIN_FLAT).metricType(metric).build()));
        try (ExampleSupport.Fixture fixture = ExampleSupport.fixture(name, req)) {
            OpenGaussMilvusClient client = fixture.client;
            JsonObject row = ExampleSupport.row(1L, "bin", "[0,0]");
            row.add("embedding", new Gson().toJsonTree(new byte[] {0, 3}));
            ExampleSupport.insertRows(client, name, row);
            float score = client.search(SearchReq.builder().collectionName(name)
                    .data(Collections.singletonList(new BinaryVec(new byte[] {0, 1}))).limit(1).build())
                    .getSearchResults().get(0).get(0).getScore();
            BigDecimal diff = BigDecimal.valueOf(score).subtract(BigDecimal.valueOf(expected)).abs();
            ExampleSupport.require(diff.compareTo(new BigDecimal("0.0001")) < 0,
                    "Binary metric matches");
        }
    }

    private static void verifySparse() {
        String name = ExampleSupport.name("sparse");
        CreateCollectionReq req = ExampleSupport.collection(name, DataType.Int64, false, null);
        req.getCollectionSchema().getFieldSchemaList().get(2).setDataType(DataType.SparseFloatVector);
        req.getCollectionSchema().getFieldSchemaList().get(2).setDimension(null);
        req.setIndexParams(Collections.singletonList(IndexParam.builder()
                .fieldName("embedding").indexType(IndexParam.IndexType.SPARSE_INVERTED_INDEX)
                .metricType(IndexParam.MetricType.IP).build()));
        try (ExampleSupport.Fixture fixture = ExampleSupport.fixture(name, req)) {
            OpenGaussMilvusClient client = fixture.client;
            JsonObject row = ExampleSupport.row(1L, "sparse", "[]");
            row.add("embedding", JsonParser.parseString("{\"0\":1,\"2\":2,\"7\":0}"));
            ExampleSupport.insertRows(client, name, row);
            Object returned = client.get(GetReq.builder().collectionName(name)
                    .ids(Collections.<Object>singletonList(1L))
                    .outputFields(Collections.singletonList("embedding")).build())
                    .getQueryResults().get(0).getEntity().get("embedding");
            ExampleSupport.require(returned instanceof SortedMap
                    && Float.valueOf(0F).equals(SortedMap.class.cast(returned).get(7L)),
                    "Explicit zero sparse coordinate preserved");
            SortedMap<Long, Float> query = new TreeMap<>();
            query.put(0L, 1F);
            query.put(2L, 2F);
            float score = client.search(SearchReq.builder().collectionName(name)
                    .data(Collections.singletonList(new SparseFloatVec(query))).limit(1).build())
                    .getSearchResults().get(0).get(0).getScore();
            ExampleSupport.require(Float.valueOf(5F).equals(score), "Sparse IP equals 5");
        }
    }
}
