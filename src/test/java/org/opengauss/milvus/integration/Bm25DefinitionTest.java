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
import static org.junit.Assert.assertTrue;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.CreateCollectionReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.CollectionDefinition;

/**
 * Validates persisted function relationships independently of any live database acceptance.
 *
 * @since 0.1.0
 */
public class Bm25DefinitionTest {
    @Test
    public void functionOutputCannotBeANonSparseOrUnrelatedAnalyzerField() {
        CreateCollectionReq request = FusionCases.legacyTextSchema("bm25_wrong_type");
        request.getCollectionSchema().getField("sparse").setDataType(DataType.FloatVector);
        request.getCollectionSchema().getField("sparse").setDimension(2);
        assertThrows(
                OpenGaussMilvusException.class, () -> CollectionDefinition.fromRequest(request));
        CreateCollectionReq wrongAnalyzer = FusionCases.legacyTextSchema("bm25_wrong_analyzer");
        wrongAnalyzer.getCollectionSchema().getField("custom_key").setEnableAnalyzer(true);
        assertThrows(
                OpenGaussMilvusException.class,
                () -> CollectionDefinition.fromRequest(wrongAnalyzer));
    }

    @Test
    public void functionDescriptionCannotContainNul() {
        CreateCollectionReq request = FusionCases.legacyTextSchema("bm25_description");
        request.getCollectionSchema().getFunctionList().get(0).setDescription("a\0b");
        assertThrows(OpenGaussMilvusException.class, () -> CollectionDefinition.fromRequest(request));
    }

    @Test
    public void functionParametersAndDuplicateOutputsAreRejected() {
        CreateCollectionReq request = FusionCases.legacyTextSchema("bm25_params");
        request.getCollectionSchema().getFunctionList().get(0).getParams().put("unknown", "value");
        assertThrows(
                OpenGaussMilvusException.class, () -> CollectionDefinition.fromRequest(request));
        CreateCollectionReq duplicate = FusionCases.legacyTextSchema("bm25_duplicate");
        duplicate
                .getCollectionSchema()
                .addFunction(duplicate.getCollectionSchema().getFunctionList().get(0));
        assertThrows(
                OpenGaussMilvusException.class, () -> CollectionDefinition.fromRequest(duplicate));
    }

    @Test
    public void bm25AutoIndexAcceptsZeroK1AndRetainsNativeExecution() {
        CollectionDefinition collection =
                CollectionDefinition.fromRequest(FusionCases.legacyTextSchema("bm25_auto"));
        io.milvus.v2.common.IndexParam request =
                io.milvus.v2.common.IndexParam.builder()
                        .fieldName("sparse")
                        .indexType(io.milvus.v2.common.IndexParam.IndexType.AUTOINDEX)
                        .metricType(io.milvus.v2.common.IndexParam.MetricType.BM25)
                        .extraParams(java.util.Collections.singletonMap("bm25_k1", 0))
                        .build();
        org.opengauss.milvus.index.IndexDefinition index =
                org.opengauss.milvus.index.IndexDefinition.from(request, collection);
        assertTrue(index.isBm25());
        assertTrue(index.isPhysical());
        assertEquals(io.milvus.v2.common.IndexParam.IndexType.AUTOINDEX, index.getIndexType());
        assertEquals(Double.valueOf(0D), index.getBm25Parameters().get("bm25_k1"));
        assertTrue(org.opengauss.milvus.index.IndexDefinition.decode(index.encode(), collection)
                .get().sameConfiguration(index));
        request.setExtraParams(java.util.Collections.singletonMap("bm25_k1", -0.01D));
        assertThrows(
                OpenGaussMilvusException.class,
                () -> org.opengauss.milvus.index.IndexDefinition.from(request, collection));
    }

    @Test
    public void bm25IndexRejectsNonfiniteAndUnknownBuildParameters() {
        CollectionDefinition collection =
                CollectionDefinition.fromRequest(FusionCases.legacyTextSchema("bm25_bad_index"));
        io.milvus.v2.common.IndexParam request =
                io.milvus.v2.common.IndexParam.builder()
                        .fieldName("sparse")
                        .indexType(io.milvus.v2.common.IndexParam.IndexType.SPARSE_INVERTED_INDEX)
                        .metricType(io.milvus.v2.common.IndexParam.MetricType.BM25)
                        .extraParams(java.util.Collections.singletonMap("bm25_k1", Double.NaN))
                        .build();
        assertThrows(
                OpenGaussMilvusException.class,
                () -> org.opengauss.milvus.index.IndexDefinition.from(request, collection));
        request.setExtraParams(java.util.Collections.singletonMap("M", 8));
        assertThrows(
                OpenGaussMilvusException.class,
                () -> org.opengauss.milvus.index.IndexDefinition.from(request, collection));
    }

    @Test
    public void generatedOutputRejectsOrdinarySparseIpRegistration() {
        CollectionDefinition collection =
                CollectionDefinition.fromRequest(
                        FusionCases.legacyTextSchema("bm25_generated_metric"));
        io.milvus.v2.common.IndexParam index =
                io.milvus.v2.common.IndexParam.builder()
                        .fieldName("sparse")
                        .indexType(io.milvus.v2.common.IndexParam.IndexType.SPARSE_INVERTED_INDEX)
                        .metricType(io.milvus.v2.common.IndexParam.MetricType.IP)
                        .build();
        assertThrows(
                OpenGaussMilvusException.class,
                () -> org.opengauss.milvus.index.IndexDefinition.from(index, collection));
    }
}
