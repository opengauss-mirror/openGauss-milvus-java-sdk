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
import io.milvus.v2.service.partition.request.CreatePartitionReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.BaseVector;
import io.milvus.v2.service.vector.request.data.BinaryVec;
import io.milvus.v2.service.vector.request.data.SparseFloatVec;
import io.milvus.v2.service.vector.response.SearchResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.schema.SchemaTest;

import java.nio.ByteBuffer;
import java.util.Collections;
import java.util.List;
import java.util.TreeMap;

/**
 * Verifies partition and template bindings between repeated metric-vector parameters.
 *
 * @since 0.1.0
 */
public class PartitionVectorIT {
    @Test
    public void binaryJaccardBindsBothVectorsBeforePartitionAndFilterValues() {
        String name = "partition_binary";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            prepare(
                    client,
                    name,
                    DataType.BinaryVector,
                    IndexParam.IndexType.BIN_FLAT,
                    IndexParam.MetricType.JACCARD);
            write(client, name, null, 1, "[0,0]");
            write(client, name, "segment", 2, "[0,1]");
            assertPartitionSearch(client, name, new BinaryVec(ByteBuffer.wrap(new byte[] {0, 0})), 1F);
        }
    }

    @Test
    public void sparseOverlapBindsItsVectorAfterPartitionAndFilterValues() {
        String name = "partition_sparse";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            prepare(
                    client,
                    name,
                    DataType.SparseFloatVector,
                    IndexParam.IndexType.SPARSE_INVERTED_INDEX,
                    IndexParam.MetricType.IP);
            write(client, name, null, 1, "{\"0\":5}");
            write(client, name, "segment", 2, "{\"0\":2}");
            TreeMap<Long, Float> vector = new TreeMap<>();
            vector.put(0L, 1F);
            assertPartitionSearch(client, name, new SparseFloatVec(vector), 2F);
        }
    }

    private void assertPartitionSearch(
            OpenGaussMilvusClient client, String name, BaseVector probe, float score) {
        for (int count : new int[] {1, 128, 129}) {
            SearchReq request = SearchReq.builder()
                    .collectionName(name)
                    .partitionNames(Collections.singletonList("segment"))
                    .data(Collections.nCopies(count, probe))
                    .filter("title == {wanted}")
                    .filterTemplateValues(Collections.singletonMap("wanted", "selected"))
                    .outputFields(Collections.singletonList("title"))
                    .limit(1)
                    .build();
            List<List<SearchResp.SearchResult>> groups = client.search(request).getSearchResults();
            assertEquals(count, groups.size());
            for (List<SearchResp.SearchResult> group : groups) {
                assertEquals(1, group.size());
                assertEquals(2L, group.get(0).getId());
                assertEquals(score, group.get(0).getScore(), 0F);
                assertEquals(Collections.singletonMap("title", "selected"), group.get(0).getEntity());
            }
        }
    }

    private void prepare(
            OpenGaussMilvusClient client,
            String name,
            DataType type,
            IndexParam.IndexType index,
            IndexParam.MetricType metric) {
        CreateCollectionReq request = SchemaTest.request(name, DataType.Int64, false);
        CreateCollectionReq.FieldSchema field =
                request.getCollectionSchema().getFieldSchemaList().get(1);
        field.setDataType(type);
        field.setDimension(type == DataType.BinaryVector ? 16 : null);
        request.setIndexParams(
                Collections.singletonList(
                        IndexParam.builder()
                                .fieldName("embedding")
                                .indexType(index)
                                .metricType(metric)
                                .build()));
        client.createCollection(request);
        client.createPartition(
                CreatePartitionReq.builder()
                        .collectionName(name)
                        .partitionName("segment")
                        .build());
    }

    private void write(
            OpenGaussMilvusClient client, String name, String partition, long key, String vector) {
        JsonObject row = InsertIT.row(key, "selected");
        row.add("embedding", JsonParser.parseString(vector));
        client.insert(
                InsertReq.builder()
                        .collectionName(name)
                        .partitionName(partition)
                        .data(Collections.singletonList(row))
                        .build());
    }
}
