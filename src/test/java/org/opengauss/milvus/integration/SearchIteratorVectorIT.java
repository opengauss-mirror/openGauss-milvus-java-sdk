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

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchIteratorReqV2;
import io.milvus.v2.service.vector.request.data.BaseVector;
import io.milvus.v2.service.vector.request.data.BinaryVec;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.request.data.SparseFloatVec;
import io.milvus.v2.service.vector.response.SearchResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.iterator.OpenGaussSearchIterator;
import org.opengauss.milvus.schema.SchemaTest;

import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Collections;
import java.util.Map;
import java.util.SortedMap;
import java.util.TreeMap;

/**
 * Checks real snapshot decoding for low-precision, binary and sparse output values.
 *
 * @since 0.1.0
 */
public class SearchIteratorVectorIT {
    @Test
    public void binarySnapshotRetainsLeadingBytesAndHammingScore() throws Exception {
        String name = "search_iterator_binary";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            CreateCollectionReq schema =
                    schema(
                            name,
                            DataType.BinaryVector,
                            IndexParam.IndexType.BIN_FLAT,
                            IndexParam.MetricType.HAMMING);
            schema.getCollectionSchema().getFieldSchemaList().get(1).setDimension(16);
            insert(client, schema, "[0,3]");
            try (OpenGaussSearchIterator iterator =
                    client.searchIteratorV2(
                            request(name, new BinaryVec(new byte[] {0, 1})).build())) {
                SearchResp.SearchResult hit = iterator.next().get(0);
                assertEquals(1F, hit.getScore(), 0F);
                ByteBuffer bytes = ByteBuffer.class.cast(hit.getEntity().get("embedding"));
                assertEquals(0, bytes.get(0));
                assertEquals(3, bytes.get(1));
            }
        }
    }

    @Test
    public void sparseSnapshotRetainsNumericCoordinatesAndExplicitZeros() throws Exception {
        String name = "search_iterator_sparse";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            CreateCollectionReq schema =
                    schema(
                            name,
                            DataType.SparseFloatVector,
                            IndexParam.IndexType.SPARSE_INVERTED_INDEX,
                            IndexParam.MetricType.IP);
            schema.getCollectionSchema().getFieldSchemaList().get(1).setDimension(null);
            insert(client, schema, "{\"0\":1,\"2\":0}");
            SortedMap<Long, Float> vector = new TreeMap<>();
            vector.put(0L, 2F);
            try (OpenGaussSearchIterator iterator =
                    client.searchIteratorV2(request(name, new SparseFloatVec(vector)).build())) {
                SearchResp.SearchResult hit = iterator.next().get(0);
                assertEquals(2F, hit.getScore(), 0F);
                Map<?, ?> values = Map.class.cast(hit.getEntity().get("embedding"));
                assertEquals(1F, values.get(0L));
                assertEquals(0F, values.get(2L));
            }
        }
    }

    @Test
    public void lowPrecisionSnapshotDecodesOfficialBuffersAndSquaredScores() throws Exception {
        for (DataType type : Arrays.asList(DataType.Float16Vector, DataType.BFloat16Vector)) {
            String name = "search_iterator_" + type.name();
            try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
                CreateCollectionReq schema =
                        schema(name, type, IndexParam.IndexType.FLAT, IndexParam.MetricType.L2);
                ByteBuffer encoded =
                        type == DataType.Float16Vector
                                ? io.milvus.common.utils.Float16Utils.f32VectorToFp16Buffer(
                                        Arrays.asList(1F, 2F))
                                : io.milvus.common.utils.Float16Utils.f32VectorToBf16Buffer(
                                        Arrays.asList(1F, 2F));
                insert(client, schema, new com.google.gson.Gson().toJson(encoded.array()));
                try (OpenGaussSearchIterator iterator =
                        client.searchIteratorV2(
                                request(name, new FloatVec(Arrays.asList(0F, 0F))).build())) {
                    SearchResp.SearchResult hit = iterator.next().get(0);
                    assertEquals(5F, hit.getScore(), 0F);
                    assertEquals(
                            4, ByteBuffer.class.cast(hit.getEntity().get("embedding")).limit());
                }
            }
        }
    }

    private static CreateCollectionReq schema(
            String name,
            DataType type,
            IndexParam.IndexType algorithm,
            IndexParam.MetricType metric) {
        CreateCollectionReq result = SchemaTest.request(name, DataType.Int64, false);
        result.getCollectionSchema().getFieldSchemaList().get(1).setDataType(type);
        result.setIndexParams(
                Collections.singletonList(
                        IndexParam.builder()
                                .fieldName("embedding")
                                .indexType(algorithm)
                                .metricType(metric)
                                .build()));
        return result;
    }

    private static void insert(
            OpenGaussMilvusClient client, CreateCollectionReq schema, String vector) {
        client.createCollection(schema);
        client.insert(
                InsertReq.builder()
                        .collectionName(schema.getCollectionName())
                        .data(Collections.singletonList(row(1L, "typed", vector)))
                        .build());
    }

    private static JsonObject row(long key, String title, String vector) {
        JsonObject result = InsertIT.row(key, title);
        result.add("embedding", JsonParser.parseString(vector));
        return result;
    }

    private static SearchIteratorReqV2.SearchIteratorReqV2Builder request(
            String name, BaseVector vector) {
        return SearchIteratorReqV2.builder()
                .collectionName(name)
                .vectors(Collections.singletonList(vector))
                .limit(1)
                .batchSize(1)
                .outputFields(Arrays.asList("title", "embedding"));
    }
}
