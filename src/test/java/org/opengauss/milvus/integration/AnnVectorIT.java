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

import org.opengauss.milvus.TestConnections;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import com.google.gson.JsonObject;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.BaseVector;
import io.milvus.v2.service.vector.request.data.BinaryVec;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.SearchResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Exercises actual SDK plans for supported typed ANN indexes.
 *
 * @since 0.1.0
 */
public class AnnVectorIT {
    @Test
    public void physicalAutoReplaysDescribedOptionsOnlyForExistingIndexes() {
        for (DataType type : Arrays.asList(DataType.FloatVector, DataType.BinaryVector)) {
            String name = "auto_replay_" + type.name();
            boolean binary = type == DataType.BinaryVector;
            try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
                client.createCollection(schema(name, type));
                io.milvus.v2.service.index.request.CreateIndexReq request = AnnIT.index(name,
                        IndexParam.IndexType.AUTOINDEX,
                        binary ? IndexParam.MetricType.HAMMING : IndexParam.MetricType.L2);
                IndexParam index = request.getIndexParams().get(0);
                index.setExtraParams(Collections.emptyMap());
                client.createIndex(request);
                index.setExtraParams(new java.util.HashMap<>(client.describeIndex(
                        io.milvus.v2.service.index.request.DescribeIndexReq.builder().collectionName(name)
                                .indexName("search_index").build()).getIndexDescByIndexName("search_index")
                        .getExtraParams()));
                client.createIndex(request);
                index.setExtraParams(Collections.singletonMap(binary ? "nlist" : "M", 8));
                org.junit.Assert.assertThrows(org.opengauss.milvus.OpenGaussMilvusException.class,
                        () -> client.createIndex(request));
            }
        }
    }

    @Test
    public void lowPrecisionAndBinaryUseTheirActualDatabaseOperatorClasses() throws Exception {
        List<DataType> fields =
                Arrays.asList(
                        DataType.Float16Vector, DataType.BFloat16Vector, DataType.BinaryVector);
        for (DataType field : fields) {
            List<IndexParam.IndexType> algorithms = field == DataType.BinaryVector
                    ? Collections.singletonList(IndexParam.IndexType.BIN_IVF_FLAT)
                    : Arrays.asList(IndexParam.IndexType.HNSW, IndexParam.IndexType.IVF_FLAT);
            for (IndexParam.IndexType algorithm : algorithms) {
                verify(
                        field,
                        algorithm,
                        field == DataType.BinaryVector
                                ? IndexParam.MetricType.HAMMING
                                : IndexParam.MetricType.L2);
            }
        }
    }

    @Test
    public void hnswConstructionBoundaryReportsEffectiveParameters() {
        for (int construction : new int[] {0, 48, 2}) {
            int connections = construction == 2 ? 2 : 48;
            int effective = 2 * connections;
            String name = "ann_construction_" + construction;
            try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
                client.createCollection(schema(name, DataType.FloatVector));
                java.util.Map<String, Object> parameters = new java.util.LinkedHashMap<>();
                parameters.put("M", connections);
                if (construction != 0) {
                    parameters.put("efConstruction", construction);
                }
                client.insert(InsertReq.builder().collectionName(name)
                        .data(Collections.singletonList(InsertIT.row(7L, "boundary"))).build());
                client.createIndex(io.milvus.v2.service.index.request.CreateIndexReq.builder()
                        .collectionName(name).indexParams(Collections.singletonList(IndexParam.builder()
                                .fieldName("embedding").indexName("boundary")
                                .indexType(IndexParam.IndexType.HNSW).metricType(IndexParam.MetricType.L2)
                                .extraParams(parameters).build())).build());
                io.milvus.v2.service.index.response.DescribeIndexResp.IndexDesc description = client.describeIndex(
                        io.milvus.v2.service.index.request.DescribeIndexReq.builder()
                                .collectionName(name).indexName("boundary").build())
                        .getIndexDescByIndexName("boundary");
                assertEquals(IndexParam.IndexType.HNSW, description.getIndexType());
                assertEquals(String.valueOf(effective), description.getExtraParams().get("efConstruction"));
                client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
                assertEquals(7L, client.search(SearchReq.builder().collectionName(name)
                        .data(Collections.singletonList(new FloatVec(Arrays.asList(1F, 2F)))).limit(1).build())
                        .getSearchResults().get(0).get(0).getId());
            }
        }
    }

    @Test
    public void highDimensionHalfIvfFailsBeforeCollectionCommit() {
        String name = "half_ivf_preflight";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            CreateCollectionReq request = schema(name, DataType.Float16Vector);
            request.getCollectionSchema().getFieldSchemaList().get(1).setDimension(2001);
            request.setIndexParams(Collections.singletonList(IndexParam.builder().fieldName("embedding")
                    .indexType(IndexParam.IndexType.IVF_FLAT).metricType(IndexParam.MetricType.L2).build()));
            org.junit.Assert.assertThrows(org.opengauss.milvus.OpenGaussMilvusException.class,
                    () -> client.createCollection(request));
            org.junit.Assert.assertFalse(client.hasCollection(
                    io.milvus.v2.service.collection.request.HasCollectionReq.builder().collectionName(name).build()));
        }
    }

    @Test
    public void highDimensionHalfExpressionMatchesSearchAndOwnershipChecks() throws Exception {
        for (int dimension : new int[] {2001, 4000}) {
            String name = "ann_half_" + dimension;
            SearchSqlTrace trace = new SearchSqlTrace();
            try (OpenGaussMilvusClient client = TestConnections.client(trace);
                    Connection observer = IntegrationSupport.observer()) {
                CreateCollectionReq request = schema(name, DataType.Float16Vector);
                request.getCollectionSchema().getFieldSchemaList().get(1).setDimension(dimension);
                client.createCollection(request);
                JsonObject row = InsertIT.row(7, "high");
                row.add("embedding", new com.google.gson.Gson().toJsonTree(new byte[dimension * 2]));
                client.insert(InsertReq.builder().collectionName(name).data(Collections.singletonList(row)).build());
                client.createIndex(AnnIT.index(name, IndexParam.IndexType.HNSW, IndexParam.MetricType.L2));
                client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
                FloatVec query = new FloatVec(Collections.nCopies(dimension, 0F));
                assertEquals(7L, client.search(SearchReq.builder().collectionName(name)
                        .data(Collections.singletonList(query)).limit(1).build())
                        .getSearchResults().get(0).get(0).getId());
                assertTrue(trace.explain(observer, true).contains("Ann Index Scan"));
            }
        }
    }

    private void verify(
            DataType field, IndexParam.IndexType algorithm, IndexParam.MetricType metric)
            throws Exception {
        String name = "ann_typed_" + field.name() + "_" + algorithm.name() + "_" + metric.name();
        SearchSqlTrace trace = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(trace);
                Connection observer = IntegrationSupport.observer()) {
            client.createCollection(schema(name, field));
            client.insert(InsertReq.builder().collectionName(name).data(rows(field)).build());
            client.createIndex(AnnIT.index(name, algorithm, metric));
            client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
            SearchResp.SearchResult hit =
                    client.search(
                                    SearchReq.builder()
                                            .collectionName(name)
                                            .data(Collections.singletonList(vector(field)))
                                            .outputFields(Collections.singletonList("embedding"))
                                            .limit(1)
                                            .build())
                            .getSearchResults()
                            .get(0)
                            .get(0);
            assertEquals(7L, hit.getId());
            assertEquals(0F, hit.getScore(), 0.00001F);

            String plan = trace.explain(observer, true);
            assertTrue(plan.contains("Ann Index Scan"));
            assertTrue(plan.contains("_og_idx_"));
        }
    }

    private static CreateCollectionReq schema(String name, DataType type) {
        CreateCollectionReq request = SchemaTest.request(name, DataType.Int64, false);
        CreateCollectionReq.FieldSchema field =
                request.getCollectionSchema().getFieldSchemaList().get(1);
        field.setDataType(type);
        field.setDimension(type == DataType.BinaryVector ? 16 : 2);
        return request;
    }

    private static List<JsonObject> rows(DataType field) {
        List<JsonObject> result = new ArrayList<>();
        for (int key = 1; key <= 64; key++) {
            JsonObject row = InsertIT.row(key, "typed");
            row.add("embedding", VectorCases.encoded(field, key));
            result.add(row);
        }
        return result;
    }

    private static BaseVector vector(DataType field) {
        if (field == DataType.BinaryVector) {
            return new BinaryVec(new byte[] {0, 7});
        }

        return new FloatVec(Arrays.asList(7F, 1F));
    }
}
