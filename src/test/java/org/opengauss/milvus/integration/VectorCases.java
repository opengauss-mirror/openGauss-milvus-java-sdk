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
import static org.opengauss.milvus.integration.PlanFixture.hits;
import static org.opengauss.milvus.integration.PlanFixture.ids;
import static org.opengauss.milvus.integration.PlanFixture.reject;
import static org.opengauss.milvus.integration.PlanFixture.require;
import static org.opengauss.milvus.integration.PlanFixture.number;
import static org.opengauss.milvus.integration.PlanFixture.row;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import io.milvus.common.utils.Float16Utils;
import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.vector.request.DeleteReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.BaseVector;
import io.milvus.v2.service.vector.request.data.BinaryVec;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.request.data.SparseFloatVec;
import io.milvus.v2.service.vector.response.GetResp;
import io.milvus.v2.service.vector.response.SearchResp;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.SortedMap;
import java.util.TreeMap;

/**
 * Plan vector fixtures, without extra combinations beyond the fixed acceptance samples.
 */
final class VectorCases {
    private VectorCases() {
        // Static acceptance cases only.
    }

    static void lowPrecision(PlanFixture f, DataType type) throws Exception {
        try (PlanFixture ignored = f) {
            CreateCollectionReq request = f.definition();
            request.getCollectionSchema().getFieldSchemaList().get(3).setDataType(type);
            f.client.createCollection(request);
            f.isCreated = true;
            f.index(IndexParam.MetricType.L2);
            f.load();
            List<Float> expected = Arrays.asList(1.5F, -2F);
            ByteBuffer bytes =
                    type == DataType.Float16Vector
                            ? Float16Utils.f32VectorToFp16Buffer(expected)
                            : Float16Utils.f32VectorToBf16Buffer(expected);
            JsonObject r = row(11, "A", "low precision", 0, 0);
            r.add("v", new Gson().toJsonTree(bytes.array()));
            f.insert(Collections.singletonList(r), null);
            Object value = f.rows("id == 11").get(11L).get("v");
            require(value instanceof ByteBuffer, "low precision buffer");
            List<Float> actual =
                    type == DataType.Float16Vector
                            ? Float16Utils.fp16BufferToVector(
                                    ((ByteBuffer) value).duplicate().order(java.nio.ByteOrder.LITTLE_ENDIAN))
                            : Float16Utils.bf16BufferToVector(
                                    ((ByteBuffer) value).duplicate().order(java.nio.ByteOrder.LITTLE_ENDIAN));
            equal(expected, actual, "low precision components");
            JsonObject bad = r.deepCopy();
            bad.addProperty("id", 99);
            bad.add("v", new Gson().toJsonTree(new byte[] {0, 0}));
            f.rejectAtomicInsert(r, bad);
            ids(f.rows("id > 0"), 11L);
        }
    }

    static void binary(PlanFixture f, IndexParam.MetricType metric) throws Exception {
        try (PlanFixture ignored = f) {
            CreateCollectionReq request = f.definition();
            CreateCollectionReq.FieldSchema field = request.getCollectionSchema().getFieldSchemaList().get(3);
            field.setDataType(DataType.BinaryVector);
            field.setDimension(8);
            f.client.createCollection(request);
            f.isCreated = true;
            f.client.createIndex(CreateIndexReq.builder().collectionName(f.name).indexParams(
                                    Collections.singletonList(IndexParam.builder().fieldName("v")
                                                    .indexType(IndexParam.IndexType.BIN_FLAT).metricType(metric)
                                                    .build())).build());
            f.load();
            List<JsonObject> batch = new ArrayList<>();
            byte[] values = {15, 3, (byte) 240};
            for (int i = 0; i < 3; i++) {
                JsonObject r = row(11 + i, "A", "binary", 0, 0);
                r.add("v", new Gson().toJsonTree(new byte[] {values[i]}));
                batch.add(r);
            }
            f.insert(batch, null);
            SearchReq search = f.searchRequest().data(Collections.singletonList(new BinaryVec(new byte[] {15})))
                            .build();
            hits(f.search(search),
                    new long[] {11, 12, 13},
                    metric == IndexParam.MetricType.HAMMING
                            ? new double[] {0, 2, 8}
                            : new double[] {0, .5, 1});
            JsonObject bad = batch.get(0).deepCopy();
            bad.addProperty("id", 99);
            bad.add("v", new Gson().toJsonTree(new byte[] {1, 2}));
            f.rejectAtomicInsert(batch.get(0), bad);
            hits(f.search(search),
                    new long[] {11, 12, 13},
                    metric == IndexParam.MetricType.HAMMING
                            ? new double[] {0, 2, 8}
                            : new double[] {0, .5, 1});
        }
    }

    static SortedMap<Long, Float> sparse(long coordinate, float weight) {
        SortedMap<Long, Float> map = new TreeMap<>();
        map.put(coordinate, weight);
        return map;
    }

    static void sparse(PlanFixture f, IndexParam.IndexType algorithm) throws Exception {
        try (PlanFixture ignored = f) {
            CreateCollectionReq request = f.definition();
            CreateCollectionReq.FieldSchema field = request.getCollectionSchema().getFieldSchemaList().get(3);
            field.setDataType(DataType.SparseFloatVector);
            field.setDimension(null);
            f.client.createCollection(request);
            f.isCreated = true;
            f.client.createIndex(CreateIndexReq.builder().collectionName(f.name).indexParams(
                                    Collections.singletonList(IndexParam.builder().fieldName("v").indexType(algorithm)
                                                    .metricType(IndexParam.MetricType.IP).extraParams(
                                                            Collections.singletonMap("drop_ratio_build", 0.0))
                                                    .build())).build());
            f.load();
            SortedMap<Long, Float> first = sparse(7, 2);
            first.put(0L, 1F);
            JsonObject a = row(11, "A", "sparse", 0, 0);
            a.add("v", new Gson().toJsonTree(first));
            JsonObject b = row(12, "A", "sparse", 0, 0);
            b.add("v", new Gson().toJsonTree(sparse(7, 1)));
            f.insert(Arrays.asList(a, b), null);
            SearchReq search = f.searchRequest().data(Collections.singletonList(new SparseFloatVec(sparse(7, 1))))
                            .build();
            hits(f.search(search), new long[] {11, 12}, new double[] {2, 1});
            JsonObject max = row(13, "B", "maximum", 0, 0);
            max.add("v", new Gson().toJsonTree(sparse(999999999L, 3)));
            f.insert(Collections.singletonList(max), null);
            equal(sparse(999999999L, 3),
                    f.rows("id == 13").get(13L).get("v"),
                    "maximum coordinate");
            JsonObject bad = max.deepCopy();
            bad.addProperty("id", 99);
            bad.add("v", new Gson().toJsonTree(sparse(1000000000L, 1)));
            reject("V04.coordinate-boundary", () -> f.insert(Collections.singletonList(bad), null));
            ids(f.rows("id > 0"), 11L, 12L, 13L);
            reject(
                    () ->
                            f.search(f.searchRequest().data(Collections.singletonList(
                                                            new SparseFloatVec(sparse(7, 1)))).searchParams(
                                                    Collections.singletonMap("drop_ratio_search", 0.1)).build()));
        }
    }

    static void duplicateWindow(PlanFixture f) throws Exception {
        try (PlanFixture ignored = f) {
            f.create();
            f.index(IndexParam.MetricType.L2);
            f.load();
            f.insert(Arrays.asList(row(11, "A", "old", 0, 0),
                            row(11, "A", "new", 1, 0),
                            row(12, "A", "other", 4, 0)),
                    null);
            SearchReq search = f.searchRequest().data(Collections.singletonList(new FloatVec(Arrays.asList(0F, 0F))))
                            .limit(2).build();
            hits(f.search(search), new long[] {11}, new double[] {0});
            GetResp get = f.client.get(GetReq.builder().collectionName(f.name).ids(Collections.singletonList(11L))
                                            .outputFields(Arrays.asList("text", "v")).build());
            equal(1, get.getQueryResults().size(), "latest row count");
            equal("new", get.getQueryResults().get(0).getEntity().get("text"), "latest text");
            equal(Arrays.asList(1F, 0F),
                    get.getQueryResults().get(0).getEntity().get("v"),
                    "latest vector");
            f.client.delete(DeleteReq.builder().collectionName(f.name).ids(Collections.singletonList(11L)).build());
            hits(f.search(search), new long[] {12}, new double[] {16});
            GetResp absent = f.client.get(GetReq.builder().collectionName(f.name).ids(Collections.singletonList(11L))
                                            .build());
            require(absent.getQueryResults().isEmpty(), "deleted get empty");
            search.setFilter("id == 11");
            hits(f.search(search), new long[] {}, new double[] {});
        }
    }

    static void windows(PlanFixture f) throws Exception {
        try (PlanFixture ignored = f) {
            f.prepare(IndexParam.MetricType.L2);
            List<BaseVector> vectors = new ArrayList<>();
            for (int i = 0; i < 16384; i++) {
                vectors.add(
                        new FloatVec(i % 2 == 0 ? Arrays.asList(1F, 0F) : Arrays.asList(0F, 1F)));
            }
            SearchResp response = f.search(f.searchRequest().data(vectors).limit(1).build());
            equal(16384, response.getSearchResults().size(), "NQ max");
            for (int i = 0; i < 16384; i++) {
                List<SearchResp.SearchResult> group = response.getSearchResults().get(i);
                equal(1, group.size(), "NQ group");
                equal(
                        i % 2 == 0 ? 11L : 12L,
                        number(group.get(0).getId()).longValue(),
                        "NQ position");
                require(Math.abs(group.get(0).getScore()) <= 1e-5, "NQ score");
            }
            hits(f.search(f.searchRequest().limit(16384).build()),
                    new long[] {11, 12, 13, 14},
                    new double[] {0, 2, 4, 5});
            hits(f.search(f.searchRequest().offset(3).limit(16381).build()),
                    new long[] {14},
                    new double[] {5});
            vectors.add(new FloatVec(Arrays.asList(1F, 0F)));
            reject(() -> f.search(f.searchRequest().data(vectors).limit(1).build()));
            for (int limit : new int[] {0, 16385}) {
                reject(() -> f.search(f.searchRequest().limit(limit).build()));
            }
            reject(() -> f.search(f.searchRequest().offset(1).limit(16384).build()));
            hits(f.search(f.searchRequest().build()),
                    new long[] {11, 12, 13, 14},
                    new double[] {0, 2, 4, 5});
        }
    }

    static void float32(PlanFixture f) throws Exception {
        try (PlanFixture ignored = f) {
            f.create();
            f.index(IndexParam.MetricType.L2);
            f.load();
            JsonObject r = row(11, "A", "float32", 0, 0);
            r.add("v", JsonParser.parseString("[1.0000000596046448,-1.0000000596046448]"));
            f.insert(Collections.singletonList(r), null);
            equal(Arrays.asList(1F, -1F), f.rows("id == 11").get(11L).get("v"), "float32 rounding");
            Map<Long, Map<String, Object>> before = f.rows("id > 0");
            for (double value
                : new double[] {Double.NaN, Double.POSITIVE_INFINITY, Double.MAX_VALUE}) {
                JsonObject bad = row(99, "A", "nonfinite", 1, 0);
                JsonArray vector = new JsonArray();
                vector.add(value);
                vector.add(0);
                bad.add("v", vector);
                f.rejectAtomicInsert(r, bad);
                equal(before, f.rows("id > 0"), "nonfinite atomic");
            }
            JsonObject bad = row(99, "A", "dimension", 1, 0);
            bad.add("v", JsonParser.parseString("[1]"));
            f.rejectAtomicInsert(r, bad);
            equal(before, f.rows("id > 0"), "dimension atomic");
        }
    }
    static com.google.gson.JsonElement encoded(DataType fieldType, int key) {
        if (fieldType == DataType.BinaryVector) {
            return new Gson().toJsonTree(new byte[] {0, (byte) key});
        }
        if (fieldType == DataType.Float16Vector || fieldType == DataType.BFloat16Vector) {
            java.nio.ByteBuffer buffer =
                    fieldType == DataType.Float16Vector
                            ? io.milvus.common.utils.Float16Utils.f32VectorToFp16Buffer(Arrays.asList((float) key, 1F))
                            : io.milvus.common.utils.Float16Utils.f32VectorToBf16Buffer(
                                    Arrays.asList((float) key, 1F));
            return new Gson().toJsonTree(buffer.array());
        }
        return new Gson().toJsonTree(Arrays.asList(key, 1));
    }
}
