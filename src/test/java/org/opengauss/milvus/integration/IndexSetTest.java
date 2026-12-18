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
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.index.IndexDefinition;
import org.opengauss.milvus.index.IndexSet;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.SchemaTest;

import java.util.Arrays;

/**
 * Checks independent index identities and rejects ambiguous or corrupt multi-field registrations.
 *
 * @since 0.1.0
 */
public class IndexSetTest {
    @Test
    public void multipleFieldsRoundTripAndResolveOnlyUnambiguousNames() {
        CollectionDefinition collection = collection();
        IndexDefinition first = index(collection, "embedding", "first");
        IndexDefinition second = index(collection, "other", "second");
        IndexSet indexes = IndexSet.of(Arrays.asList(first, second), collection);
        IndexSet restored = IndexSet.decode(indexes.encode(), collection);
        assertEquals(2, restored.all().size());
        assertEquals("other", restored.select("other", null).get().getFieldName());
        assertEquals("embedding", restored.select(null, "first").get().getFieldName());
        assertTrue(!restored.select("missing", null).isPresent());
        assertThrows(OpenGaussMilvusException.class, () -> restored.select(null, null));
    }

    @Test
    public void duplicateFieldsNamesAndMismatchedSelectorsAreRejected() {
        CollectionDefinition collection = collection();
        IndexDefinition first = index(collection, "embedding", "same");
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        IndexSet.of(
                                Arrays.asList(first, index(collection, "other", "same")),
                                collection));
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        IndexSet.of(
                                Arrays.asList(first, index(collection, "embedding", "another")),
                                collection));
        IndexSet indexes =
                IndexSet.of(Arrays.asList(first, index(collection, "other", "second")), collection);
        assertTrue(!indexes.select("embedding", "second").isPresent());
    }

    @Test
    public void emptyAndLegacySingletonRegistrationsKeepTheirOriginalShape() {
        CollectionDefinition collection = collection();
        assertTrue(IndexSet.decode("[]", collection).all().isEmpty());
        IndexDefinition first = index(collection, "embedding", "first");
        IndexSet singleton = IndexSet.decode(first.encode(), collection);
        assertEquals(first.getFieldName(), singleton.select(null, null).get().getFieldName());
        assertEquals(first.encode(), singleton.encode());
        assertThrows(OpenGaussMilvusException.class, () -> IndexSet.decode("[null]", collection));
        assertThrows(OpenGaussMilvusException.class, () -> IndexSet.decode("{}", collection));
    }

    private static CollectionDefinition collection() {
        return CollectionDefinition.fromRequest(request());
    }

    private static CreateCollectionReq request() {
        CreateCollectionReq request = SchemaTest.request("multi_indexes", DataType.Int64, false);
        request.getCollectionSchema()
                .addField(
                        AddFieldReq.builder()
                                .fieldName("other")
                                .dataType(DataType.FloatVector)
                                .dimension(3)
                                .build());
        return request;
    }

    private static IndexDefinition index(
            CollectionDefinition collection, String field, String name) {
        return IndexDefinition.from(param(field, name), collection);
    }

    private static IndexParam param(String field, String name) {
        return IndexParam.builder()
                .fieldName(field)
                .indexName(name)
                .indexType(IndexParam.IndexType.FLAT)
                .metricType(IndexParam.MetricType.L2)
                .build();
    }
}
