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

package org.opengauss.milvus.vector;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.vector.request.SearchReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.index.IndexDefinition;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.SchemaTest;

import java.util.LinkedHashMap;
import java.util.Collections;
import java.util.Map;

/**
 * Validates advanced search options independently of SQL construction.
 *
 * @since 0.1.0
 */
public class SearchOptionsTest {
    @Test
    public void sparseExactOnlyAcceptsZeroSearchPruning() {
        CreateCollectionReq request = SchemaTest.request("sparse_options", DataType.Int64, false);
        CreateCollectionReq.FieldSchema field = request.getCollectionSchema().getFieldSchemaList().get(1);
        field.setDataType(DataType.SparseFloatVector);
        field.setDimension(null);
        CollectionDefinition collection = CollectionDefinition.fromRequest(request);
        IndexDefinition index = IndexDefinition.from(
                IndexParam.builder().fieldName("embedding").indexType(IndexParam.IndexType.SPARSE_WAND)
                        .metricType(IndexParam.MetricType.IP).build(),
                collection);
        SearchReq search = SearchReq.builder()
                .searchParams(Collections.singletonMap("drop_ratio_search", 0D)).build();
        assertEquals(Collections.emptyMap(), SearchOptions.from(search, index, collection).settings());
        assertThrows(OpenGaussMilvusException.class, () -> options(search));
        search.setSearchParams(Collections.singletonMap("drop_ratio_search", 0.25D));
        assertThrows(OpenGaussMilvusException.class, () -> SearchOptions.from(search, index, collection));
    }

    @Test
    public void unknownTuningAndUnsupportedGroupingDoNotDisappear() {
        Map<String, Object> values = new LinkedHashMap<>();
        values.put("probes", 2);
        assertThrows(
                OpenGaussMilvusException.class,
                () -> options(SearchReq.builder().searchParams(values).build()));
        assertThrows(
                OpenGaussMilvusException.class,
                () -> options(SearchReq.builder().groupByFieldName("embedding").build()));
        assertThrows(
                OpenGaussMilvusException.class,
                () -> options(SearchReq.builder().groupByFieldName("title").groupSize(2).build()));
        assertThrows(
                OpenGaussMilvusException.class,
                () -> options(SearchReq.builder().groupSize(1).build()));
    }

    @Test
    public void rangeBoundsMustBeFiniteOrderedAndDependOnRadius() {
        Map<String, Object> values = new LinkedHashMap<>();
        values.put("range_filter", 1);
        assertThrows(
                OpenGaussMilvusException.class,
                () -> options(SearchReq.builder().searchParams(values).build()));
        values.put("radius", Double.NaN);
        assertThrows(
                OpenGaussMilvusException.class,
                () -> options(SearchReq.builder().searchParams(values).build()));
        values.put("radius", 1);
        assertThrows(
                OpenGaussMilvusException.class,
                () -> options(SearchReq.builder().searchParams(values).build()));
    }

    @Test
    public void roundingChangesReturnedScoresAndLeavesUnroundedModeAlone() {
        assertEquals(
                0.06F, options(SearchReq.builder().roundDecimal(2).build()).round(0.0625F), 0F);
        assertEquals(
                0.56F, options(SearchReq.builder().roundDecimal(2).build()).round(0.5625F), 0F);
        assertEquals(0.0625F, options(SearchReq.builder().build()).round(0.0625F), 0F);
        assertThrows(
                OpenGaussMilvusException.class,
                () -> options(SearchReq.builder().roundDecimal(7).build()));
    }

    private static SearchOptions options(SearchReq request) {
        CollectionDefinition collection =
                CollectionDefinition.fromRequest(
                        SchemaTest.request("advanced", DataType.Int64, false));
        IndexDefinition index =
                IndexDefinition.from(
                        IndexParam.builder()
                                .fieldName("embedding")
                                .indexType(IndexParam.IndexType.FLAT)
                                .metricType(IndexParam.MetricType.L2)
                                .build(),
                        collection);
        return SearchOptions.from(request, index, collection);
    }
}
