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
        IndexDefinition auto = IndexDefinition.from(
                request(IndexParam.IndexType.AUTOINDEX, Collections.emptyMap()), collection());
        assertEquals(IndexParam.IndexType.AUTOINDEX, auto.getIndexType());
        assertTrue(auto.isPhysical());
        assertEquals(Integer.valueOf(16), auto.getParameters().get("M"));
        assertEquals(Integer.valueOf(128), auto.getParameters().get("efConstruction"));
        CollectionDefinition persisted = collection().withPartitions(true);
        assertTrue(IndexDefinition.decode(auto.encode(), persisted).get().sameConfiguration(auto));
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
    public void ordinarySparseBuildRatioIsLogicalValidatedAndPersisted() {
        CollectionDefinition sparse = collectionFor(DataType.SparseFloatVector, null);
        for (IndexParam.IndexType type : new IndexParam.IndexType[] {
            IndexParam.IndexType.SPARSE_INVERTED_INDEX, IndexParam.IndexType.SPARSE_WAND
        }) {
            IndexParam request = request(type, Collections.emptyMap());
            request.setMetricType(IndexParam.MetricType.IP);
            IndexDefinition defaults = IndexDefinition.from(request, sparse);
            assertEquals(0D, defaults.getSparseBuildDropRatio(), 0D);
            com.google.gson.JsonArray legacy =
                    com.google.gson.JsonParser.parseString(defaults.encode()).getAsJsonArray();
            legacy.get(0).getAsJsonObject().remove("sparseBuildDropRatio");
            assertTrue(IndexDefinition.decode(legacy.toString(), sparse).get().sameConfiguration(defaults));
            for (double ratio : new double[] {0D, 0.2D, Math.nextDown(1D)}) {
                request.setExtraParams(Collections.singletonMap("drop_ratio_build", ratio));
                IndexDefinition index = IndexDefinition.from(request, sparse);
                assertFalse(index.isPhysical());
                assertEquals(ratio, index.getSparseBuildDropRatio(), 0D);
                assertTrue(IndexDefinition.decode(index.encode(), sparse).get().sameConfiguration(index));
                assertEquals(ratio == 0D, defaults.sameConfiguration(index));
            }
            for (Object invalid : new Object[] {-0.1D, 1D, Double.NaN, Double.POSITIVE_INFINITY, true, null}) {
                request.setExtraParams(Collections.singletonMap("drop_ratio_build", invalid));
                assertThrows(OpenGaussMilvusException.class, () -> IndexDefinition.from(request, sparse));
            }
            request.setExtraParams(Collections.singletonMap("unknown", 0.2D));
            assertThrows(OpenGaussMilvusException.class, () -> IndexDefinition.from(request, sparse));
        }
    }

    @Test
    public void hnswAcceptsConstructionAtMAndDefaultsAtLeastToM() {
        Map<String, Object> parameters = new LinkedHashMap<>();
        parameters.put("M", 48);
        IndexDefinition omitted = IndexDefinition.from(
                request(IndexParam.IndexType.HNSW, parameters), collection());
        assertTrue(omitted.getParameters().get("efConstruction") >= 48);
        parameters.put("efConstruction", 48);
        IndexDefinition explicit = IndexDefinition.from(
                request(IndexParam.IndexType.HNSW, parameters), collection());
        assertEquals(Integer.valueOf(48), explicit.getParameters().get("efConstruction"));
        parameters.clear();
        parameters.put("M", 100);
        assertEquals(Integer.valueOf(100), IndexDefinition.from(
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
