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

package org.opengauss.milvus.schema;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.CreateCollectionReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.index.IndexDefinition;

import java.util.LinkedHashMap;
import java.util.Collections;
import java.util.Map;

/**
 * Validates public ANN configuration before physical DDL begins.
 *
 * @since 0.1.0
 */
public class AnnDefinitionTest {
    @Test
    public void autoIndexPreservesThePublicTypeAndUsesTheDenseBackendDefaults() {
        CollectionDefinition persisted = collection().withPartitions(true);
        IndexDefinition auto = IndexDefinition.from(
                request(IndexParam.IndexType.AUTOINDEX, Collections.emptyMap()), persisted);
        assertEquals(IndexParam.IndexType.AUTOINDEX, auto.getIndexType());
        assertTrue(auto.isPhysical());
        assertEquals(Integer.valueOf(16), auto.getParameters().get("M"));
        assertEquals(Integer.valueOf(128), auto.getParameters().get("efConstruction"));
        assertTrue(IndexDefinition.decode(auto.encode(), persisted).get().sameConfiguration(auto));
        String tuned = auto.encode().replace("\"M\":16", "\"M\":48")
                .replace("\"efConstruction\":128", "\"efConstruction\":96");
        IndexDefinition restored = IndexDefinition.decode(tuned, persisted).get();
        assertTrue(restored.sameConfiguration(auto));
        assertEquals(Integer.valueOf(48), restored.getParameters().get("M"));
        assertEquals(Integer.valueOf(96), restored.getParameters().get("efConstruction"));
        assertThrows(OpenGaussMilvusException.class,
                () -> IndexDefinition.from(request(IndexParam.IndexType.AUTOINDEX,
                        Collections.singletonMap("M", 16)), collection()));
    }

    @Test
    public void binaryAutoIndexUsesIvfAndRejectsJaccard() {
        CollectionDefinition binary = collectionFor(DataType.BinaryVector, 8);
        IndexParam request = request(IndexParam.IndexType.AUTOINDEX, Collections.emptyMap());
        request.setMetricType(IndexParam.MetricType.HAMMING);
        IndexDefinition auto = IndexDefinition.from(request, binary);
        assertTrue(auto.isPhysical());
        assertEquals(Integer.valueOf(100), auto.getParameters().get("nlist"));
        request.setMetricType(IndexParam.MetricType.JACCARD);
        assertThrows(OpenGaussMilvusException.class, () -> IndexDefinition.from(request, binary));
    }

    @Test
    public void sparseWandAndAutoIndexRetainExactIpExecution() {
        CollectionDefinition sparse = collectionFor(DataType.SparseFloatVector, null);
        for (IndexParam.IndexType type : new IndexParam.IndexType[] {
            IndexParam.IndexType.SPARSE_WAND, IndexParam.IndexType.AUTOINDEX
        }) {
            IndexParam request = request(type, Collections.emptyMap());
            request.setMetricType(IndexParam.MetricType.IP);
            IndexDefinition index = IndexDefinition.from(request, sparse);
            assertEquals(type, index.getIndexType());
            assertFalse(index.isPhysical());
            assertTrue(IndexDefinition.decode(index.encode(), sparse).get().sameConfiguration(index));
            request.setMetricType(IndexParam.MetricType.L2);
            assertThrows(OpenGaussMilvusException.class, () -> IndexDefinition.from(request, sparse));
        }
    }

    @Test
    public void binaryAndSparseHnswAreOutsideTheAdapterContract() {
        for (DataType type : new DataType[] {DataType.BinaryVector, DataType.SparseFloatVector}) {
            IndexParam request = request(IndexParam.IndexType.HNSW, Collections.emptyMap());
            request.setMetricType(type == DataType.BinaryVector
                    ? IndexParam.MetricType.HAMMING : IndexParam.MetricType.IP);
            assertThrows(OpenGaussMilvusException.class,
                    () -> IndexDefinition.from(request,
                            collectionFor(type, type == DataType.BinaryVector ? 8 : null)));
        }
    }

    @Test
    public void sharedFieldsAllowLargeBinaryAndNullableHalfVectors() {
        for (DataType type : new DataType[] {DataType.BinaryVector, DataType.Float16Vector, DataType.BFloat16Vector}) {
            int dimension = type == DataType.BinaryVector ? 65536 : 8;
            io.milvus.grpc.FieldSchema wire = io.milvus.grpc.FieldSchema.newBuilder()
                    .setFieldID(101).setName("embedding").setNullable(true)
                    .setDataType(io.milvus.grpc.DataType.valueOf(type.name()))
                    .addTypeParams(io.milvus.grpc.KeyValuePair.newBuilder().setKey("dim")
                            .setValue(Integer.toString(dimension))).build();
            FieldDefinition field = new FieldDefinition(wire);
            assertTrue(field.isNullable());
            assertEquals(dimension, field.getDimension());
            assertThrows(OpenGaussMilvusException.class, () -> collectionFor(type, 83886081));
        }
    }

    @Test
    public void ordinarySparseBuildRatioIsLogicalValidatedAndPersisted() {
        CollectionDefinition sparse = collectionFor(DataType.SparseFloatVector, null);
        for (IndexParam.IndexType type : new IndexParam.IndexType[] {
            IndexParam.IndexType.AUTOINDEX,
            IndexParam.IndexType.SPARSE_INVERTED_INDEX, IndexParam.IndexType.SPARSE_WAND
        }) {
            IndexParam request = request(type, Collections.emptyMap());
            request.setMetricType(IndexParam.MetricType.IP);
            IndexDefinition defaults = IndexDefinition.from(request, sparse);
            assertEquals(0D, defaults.getSparseBuildDropRatio(), 0D);
            assertTrue(IndexDefinition.decode(defaults.encode(), sparse).get().sameConfiguration(defaults));
            String tiny = defaults.encode().replace("\"drop_ratio_build\":0.0", "\"drop_ratio_build\":1e-500");
            assertThrows(OpenGaussMilvusException.class, () -> IndexDefinition.decode(tiny, sparse));
            request.setExtraParams(Collections.singletonMap("drop_ratio_build", 0D));
            assertTrue(defaults.sameConfiguration(IndexDefinition.from(request, sparse)));
            for (Object invalid : new Object[] {"1e-500", 0.2D, Math.nextDown(1D), -0.1D, 1D,
                    Double.NaN, Double.POSITIVE_INFINITY, true, null}) {
                request.setExtraParams(Collections.singletonMap("drop_ratio_build", invalid));
                assertThrows(OpenGaussMilvusException.class, () -> IndexDefinition.from(request, sparse));
            }
            request.setExtraParams(Collections.singletonMap("unknown", 0.2D));
            assertThrows(OpenGaussMilvusException.class, () -> IndexDefinition.from(request, sparse));
        }
    }

    @Test
    public void hnswNormalizesExplicitAndDefaultConstructionToTwiceM() {
        Map<String, Object> parameters = new LinkedHashMap<>();
        parameters.put("M", 48);
        IndexDefinition omitted = IndexDefinition.from(
                request(IndexParam.IndexType.HNSW, parameters), collection());
        assertEquals(Integer.valueOf(96), omitted.getParameters().get("efConstruction"));
        parameters.put("efConstruction", 48);
        IndexDefinition explicit = IndexDefinition.from(
                request(IndexParam.IndexType.HNSW, parameters), collection());
        assertEquals(Integer.valueOf(96), explicit.getParameters().get("efConstruction"));
        parameters.clear();
        parameters.put("M", 100);
        assertEquals(Integer.valueOf(200), IndexDefinition.from(
                request(IndexParam.IndexType.HNSW, parameters), collection())
                .getParameters().get("efConstruction"));
    }

    @Test
    public void hnswPreservesExplicitAlgorithmAndNormalizedParameters() {
        Map<String, Object> parameters = new LinkedHashMap<>();
        parameters.put("M", 8);
        parameters.put("efConstruction", 64);
        IndexDefinition definition =
                IndexDefinition.from(request(IndexParam.IndexType.HNSW, parameters), collection());
        parameters.put("M", 32);
        assertEquals(IndexParam.IndexType.HNSW, definition.getIndexType());
        assertEquals(Integer.valueOf(8), definition.getParameters().get("M"));
    }

    @Test
    public void ivfUsesExplicitListCountAndRejectsUnknownOrFractionalOptions() {
        Map<String, Object> parameters = new LinkedHashMap<>();
        parameters.put("nlist", 2);
        IndexDefinition definition =
                IndexDefinition.from(
                        request(IndexParam.IndexType.IVF_FLAT, parameters), collection());
        assertEquals(Integer.valueOf(2), definition.getParameters().get("nlist"));
        parameters.put("nlist", 2.5);
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        IndexDefinition.from(
                                request(IndexParam.IndexType.IVF_FLAT, parameters), collection()));
        parameters.clear();
        parameters.put("lists", 2);
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        IndexDefinition.from(
                                request(IndexParam.IndexType.IVF_FLAT, parameters), collection()));
    }

    @Test
    public void incompatibleAndOutOfRangeHnswParametersAreRejected() {
        Map<String, Object> parameters = new LinkedHashMap<>();
        parameters.put("M", 8);
        parameters.put("efConstruction", 7);
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        IndexDefinition.from(
                                request(IndexParam.IndexType.HNSW, parameters), collection()));
        parameters.put("efConstruction", 64);
        parameters.put("M", "8); DROP TABLE anything");
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        IndexDefinition.from(
                                request(IndexParam.IndexType.HNSW, parameters), collection()));
    }

    @Test
    public void physicalIndexConfigurationSurvivesCollectionRename() {
        CollectionDefinition original = collection();
        CollectionDefinition current = original.withPartitions(true);
        Map<String, Object> parameters = new LinkedHashMap<>();
        parameters.put("M", 8);
        IndexDefinition index =
                IndexDefinition.from(request(IndexParam.IndexType.HNSW, parameters), current);
        CollectionDefinition renamed = current.withName("renamed_ann");
        assertEquals(original.getCollectionId(), renamed.getCollectionId());
        assertEquals(1, renamed.getSchemaRevision());
        assertTrue(renamed.partitionLoaded("_default"));
        assertTrue(IndexDefinition.decode(index.encode(), renamed).get().sameConfiguration(index));
    }

    @Test
    public void missingPublicAlgorithmDoesNotUseLegacyDecodeInference() {
        IndexParam request = request(null, new LinkedHashMap<>());
        assertThrows(
                OpenGaussMilvusException.class, () -> IndexDefinition.from(request, collection()));
    }

    private static CollectionDefinition collection() {
        return CollectionDefinition.fromRequest(
                SchemaTest.request("ann_contract", DataType.Int64, false));
    }

    private static CollectionDefinition collectionFor(DataType type, Integer dimensions) {
        CreateCollectionReq request = SchemaTest.request("ann_typed", DataType.Int64, false);
        CreateCollectionReq.FieldSchema vector = request.getCollectionSchema().getFieldSchemaList().get(1);
        vector.setDataType(type);
        vector.setDimension(dimensions);
        return CollectionDefinition.fromRequest(request);
    }

    private static IndexParam request(IndexParam.IndexType type, Map<String, Object> parameters) {
        return IndexParam.builder()
                .fieldName("embedding")
                .indexName("search_index")
                .indexType(type)
                .metricType(IndexParam.MetricType.L2)
                .extraParams(parameters)
                .build();
    }
}
