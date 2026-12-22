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
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.exception.ErrorCode;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.BFloat16Vec;
import io.milvus.v2.service.vector.request.data.BaseVector;
import io.milvus.v2.service.vector.request.data.Float16Vec;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.SearchResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.index.IndexDefinition;
import org.opengauss.milvus.index.IndexSet;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.SchemaTest;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Verifies FLAT+COSINE NaN distance normalization, physical ANN preservation, and annsField handling.
 *
 * @since 0.1.0
 */
public class SearchCosineAndAnnsFieldTest {
    private static final String EXPECTED_FLAT_COSINE =
            "COALESCE(NULLIF((\"f101\" <=> ?::pg_catalog.vector(2)), 'NaN'::float8), 1.0::float8)";

    @Test
    public void flatCosineRejectsZeroAfterQuantization() {
        FloatVec zero = new FloatVec(Arrays.asList(-0.0F, 0.0F));
        FloatVec tiny = new FloatVec(Arrays.asList(Float.MIN_VALUE, 0.0F));
        assertFlatZeroRejected(DataType.FloatVector, zero);
        assertFlatZeroRejected(DataType.Float16Vector, new Float16Vec(new byte[4]));
        assertFlatZeroRejected(DataType.BFloat16Vector, new BFloat16Vec(new byte[4]));
        assertFlatZeroRejected(DataType.Float16Vector, tiny);
        assertFlatZeroRejected(DataType.BFloat16Vector, tiny);
    }

    private static void assertFlatZeroRejected(DataType type, BaseVector vector) {
        CreateCollectionReq request = SchemaTest.request("flat_zero", DataType.Int64, false);
        request.getCollectionSchema().getFieldSchemaList().get(1).setDataType(type);
        CollectionDefinition collection = CollectionDefinition.fromRequest(request).withPartitions(true);
        IndexSet indexes = flatIndex(collection, "embedding", IndexParam.MetricType.COSINE);
        VectorSqlStubs.Harness harness = new VectorSqlStubs.Harness()
                .collection(collection).indexes(indexes.encode());
        assertZeroRejected(harness, collection, vector);
    }

    @Test
    public void physicalHnswCosineRejectsZeroBeforeSearch() {
        CollectionDefinition collection = singleVectorCollection("hnsw_zero");
        IndexSet indexes = hnswCosineIndex(collection);
        VectorSqlStubs.Harness harness = new VectorSqlStubs.Harness()
                .collection(collection).indexes(indexes.encode())
                .rowsProvider(recorded -> pgIndexRows(collection, recorded, indexes.all().get(0)));
        assertZeroRejected(harness, collection, new FloatVec(Arrays.asList(0.0F, 0.0F)));
    }

    private static void assertZeroRejected(
            VectorSqlStubs.Harness harness, CollectionDefinition collection, BaseVector vector) {
        try (JdbcSession session = harness.openSession(collection.getName())) {
            SearchExecutor executor = new SearchExecutor(session);
            SearchReq request = SearchReq.builder().collectionName(collection.getName())
                    .data(Collections.singletonList(vector)).limit(3).build();
            OpenGaussMilvusException failure = assertThrows(OpenGaussMilvusException.class,
                    () -> session.run(sql -> executor.prepareRoutes(
                            sql, Collections.singletonList(request)).read(sql)));
            assertEquals(ErrorCode.INVALID_PARAMS, failure.getErrorCode());
            assertTrue(failure.getMessage().contains("nonzero query vector"));
            for (VectorSqlStubs.RecordedSql item : harness.executed()) {
                assertFalse(item.sql.startsWith("DECLARE ") || item.sql.contains("<=>"));
            }
        }
    }

    @Test
    public void flatCosineNormalizesNaNOnceAndSupportsRange() {
        CollectionDefinition collection = singleVectorCollection("flat_cosine_zero");
        IndexSet indexes = flatIndex(collection, "embedding", IndexParam.MetricType.COSINE);
        VectorSqlStubs.Harness harness = new VectorSqlStubs.Harness()
                .collection(collection)
                .indexes(indexes.encode())
                .rowsProvider(recorded -> {
                    if (recorded.sql.startsWith("FETCH FORWARD ")) {
                        return Collections.singletonList(new Object[] {0, 7L, 1.0D});
                    }
                    return Collections.emptyList();
                });

        try (JdbcSession session = harness.openSession("flat_cosine_zero")) {
            SearchExecutor executor = new SearchExecutor(session);
            Map<String, Object> rangeParams = new HashMap<>();
            rangeParams.put("radius", 0.0D);
            SearchReq request = SearchReq.builder()
                    .collectionName(collection.getName())
                    .annsField("embedding")
                    .data(Collections.singletonList(new FloatVec(Arrays.asList(1.0F, 0.0F))))
                    .searchParams(rangeParams)
                    .limit(5)
                    .build();

            SearchResp response = session.run(sql -> executor.prepareRoutes(
                    sql, Collections.singletonList(request)).read(sql).get(0));
            assertEquals(1, response.getSearchResults().size());
            assertEquals(1, response.getSearchResults().get(0).size());
            assertEquals(7L, response.getSearchResults().get(0).get(0).getId());
            assertEquals(0.0F, response.getSearchResults().get(0).get(0).getScore(), 0.0F);

            VectorSqlStubs.RecordedSql cursor = findCursorDeclare(harness.executed());
            assertTrue("Expected FLAT+COSINE COALESCE/NULLIF expression in: " + cursor.sql,
                    cursor.sql.contains(EXPECTED_FLAT_COSINE));
            assertEquals("Cosine operator must be evaluated only once",
                    1, countOccurrences(cursor.sql, "<=>"));
            assertEquals(Arrays.asList("[1.0,0.0]", "_default", 1.0D, 5L), cursor.bindings);
        }
    }

    @Test
    public void physicalHnswCosineKeepsRawDistanceOperator() {
        CollectionDefinition collection = singleVectorCollection("hnsw_cosine_untouched");
        IndexSet hnswIndexes = hnswCosineIndex(collection);
        IndexDefinition physical = hnswIndexes.all().get(0);
        VectorSqlStubs.Harness hnswHarness = new VectorSqlStubs.Harness()
                .collection(collection)
                .indexes(hnswIndexes.encode())
                .rowsProvider(recorded -> pgIndexRows(collection, recorded, physical));

        try (JdbcSession session = hnswHarness.openSession("hnsw_cosine_untouched")) {
            SearchExecutor executor = new SearchExecutor(session);
            SearchReq request = SearchReq.builder()
                    .collectionName(collection.getName())
                    .data(Collections.singletonList(new FloatVec(Arrays.asList(1.0F, 0.0F))))
                    .limit(3)
                    .build();
            session.run(sql -> executor.prepareRoutes(
                    sql, Collections.singletonList(request)).read(sql));
            VectorSqlStubs.RecordedSql cursor = findCursorDeclare(hnswHarness.executed());
            assertTrue(cursor.sql.contains("(\"f101\" <=> ?::pg_catalog.vector(2)) AS \"__distance\""));
            assertFalse("HNSW+COSINE must not wrap <=>", cursor.sql.contains("NULLIF("));
        }
    }

    @Test
    public void flatL2KeepsRawDistanceOperator() {
        CollectionDefinition l2Collection = singleVectorCollection("flat_l2_untouched");
        IndexSet l2Indexes = flatIndex(l2Collection, "embedding", IndexParam.MetricType.L2);
        VectorSqlStubs.Harness l2Harness = new VectorSqlStubs.Harness()
                .collection(l2Collection)
                .indexes(l2Indexes.encode());
        try (JdbcSession session = l2Harness.openSession("flat_l2_untouched")) {
            SearchExecutor executor = new SearchExecutor(session);
            SearchReq request = SearchReq.builder()
                    .collectionName(l2Collection.getName())
                    .data(Collections.singletonList(new FloatVec(Arrays.asList(0.0F, 0.0F))))
                    .limit(3)
                    .build();
            session.run(sql -> executor.prepareRoutes(
                    sql, Collections.singletonList(request)).read(sql));
            VectorSqlStubs.RecordedSql cursor = findCursorDeclare(l2Harness.executed());
            assertEquals("[0.0,0.0]", cursor.bindings.get(0));
            assertTrue(cursor.sql.contains("(\"f101\" <-> ?::pg_catalog.vector(2)) AS \"__distance\""));
            assertFalse(cursor.sql.contains("NULLIF("));
        }
    }

    @Test
    public void blankAnnsFieldAutoSelectsSingleVector() {
        CollectionDefinition single = singleVectorCollection("anns_single_ws");
        IndexSet singleIndexes = flatIndex(single, "embedding", IndexParam.MetricType.COSINE);
        VectorSqlStubs.Harness singleHarness = new VectorSqlStubs.Harness()
                .collection(single)
                .indexes(singleIndexes.encode());
        try (JdbcSession session = singleHarness.openSession("anns_single_ws")) {
            SearchExecutor executor = new SearchExecutor(session);
            SearchReq blankField = SearchReq.builder()
                    .collectionName(single.getName())
                    .annsField("   \t ")
                    .data(Collections.singletonList(new FloatVec(Arrays.asList(1.0F, 0.0F))))
                    .limit(2)
                    .build();
            List<SearchResp> ok = session.run(sql -> executor.prepareRoutes(
                    sql, Collections.singletonList(blankField)).read(sql));
            assertEquals(1, ok.size());

            SearchReq paddedField = SearchReq.builder()
                    .collectionName(single.getName())
                    .annsField(" embedding ")
                    .data(Collections.singletonList(new FloatVec(Arrays.asList(1.0F, 0.0F))))
                    .limit(2)
                    .build();
            assertThrows(
                    OpenGaussMilvusException.class,
                    () -> session.run(sql -> executor.prepareRoutes(
                            sql, Collections.singletonList(paddedField))));
        }
    }

    @Test
    public void blankAnnsFieldRejectedForMultiVector() {
        CollectionDefinition multi = multiVectorCollection("anns_multi_ws");
        IndexSet multiIndexes = multiFlatCosineIndexes(multi);
        VectorSqlStubs.Harness multiHarness = new VectorSqlStubs.Harness()
                .collection(multi)
                .indexes(multiIndexes.encode());
        try (JdbcSession session = multiHarness.openSession("anns_multi_ws")) {
            SearchExecutor executor = new SearchExecutor(session);
            SearchReq blankMulti = SearchReq.builder()
                    .collectionName(multi.getName())
                    .annsField("   ")
                    .data(Collections.singletonList(new FloatVec(Arrays.asList(1.0F, 0.0F))))
                    .limit(2)
                    .build();
            OpenGaussMilvusException error = assertThrows(
                    OpenGaussMilvusException.class,
                    () -> session.run(sql -> executor.prepareRoutes(
                            sql, Collections.singletonList(blankMulti))));
            assertTrue(error.getMessage().contains("Multiple vector fields require an explicit annsField"));
        }
    }

    private static IndexSet hnswCosineIndex(CollectionDefinition collection) {
        Map<String, Object> hnswParams = new HashMap<>();
        hnswParams.put("M", 16);
        hnswParams.put("efConstruction", 64);
        return IndexSet.requested(
                Collections.singletonList(IndexParam.builder()
                        .fieldName("embedding")
                        .indexType(IndexParam.IndexType.HNSW)
                        .metricType(IndexParam.MetricType.COSINE)
                        .extraParams(hnswParams)
                        .build()),
                collection);
    }

    private static List<Object[]> pgIndexRows(
            CollectionDefinition collection, VectorSqlStubs.RecordedSql recorded, IndexDefinition physical) {
        if (!recorded.sql.contains("FROM pg_catalog.pg_index")) {
            return Collections.emptyList();
        }
        return Collections.singletonList(new Object[] {
            101L,
            physical.getPhysicalName(),
            "og_milvus:v1:ann:" + collection.getTableName().substring(9) + ":101",
            "hnsw",
            "f101",
            "vector_cosine_ops",
            1,
            Boolean.TRUE,
            "{m=16,ef_construction=64}",
            Boolean.TRUE
        });
    }

    private static CollectionDefinition multiVectorCollection(String name) {
        CreateCollectionReq multiReq = SchemaTest.request(name, DataType.Int64, false);
        multiReq.getCollectionSchema().addField(
                AddFieldReq.builder()
                        .fieldName("embedding_b")
                        .dataType(DataType.FloatVector)
                        .dimension(2)
                        .build());
        return CollectionDefinition.fromRequest(multiReq).withPartitions(true);
    }

    private static IndexSet multiFlatCosineIndexes(CollectionDefinition multi) {
        return IndexSet.requested(
                Arrays.asList(
                        IndexParam.builder()
                                .fieldName("embedding")
                                .indexName("idx_a")
                                .indexType(IndexParam.IndexType.FLAT)
                                .metricType(IndexParam.MetricType.COSINE)
                                .build(),
                        IndexParam.builder()
                                .fieldName("embedding_b")
                                .indexName("idx_b")
                                .indexType(IndexParam.IndexType.FLAT)
                                .metricType(IndexParam.MetricType.COSINE)
                                .build()),
                multi);
    }

    private static CollectionDefinition singleVectorCollection(String name) {
        return CollectionDefinition.fromRequest(SchemaTest.request(name, DataType.Int64, false)).withPartitions(true);
    }

    private static IndexSet flatIndex(
            CollectionDefinition collection, String field, IndexParam.MetricType metric) {
        return IndexSet.requested(
                Collections.singletonList(IndexParam.builder()
                        .fieldName(field)
                        .indexType(IndexParam.IndexType.FLAT)
                        .metricType(metric)
                        .build()),
                collection);
    }

    private static VectorSqlStubs.RecordedSql findCursorDeclare(
            List<VectorSqlStubs.RecordedSql> recorded) {
        for (VectorSqlStubs.RecordedSql item : recorded) {
            if (item.sql.startsWith("DECLARE ")) {
                return item;
            }
        }
        throw new AssertionError("No cursor DECLARE statement recorded");
    }

    private static int countOccurrences(String text, String token) {
        int count = 0;
        int from = 0;
        while ((from = text.indexOf(token, from)) >= 0) {
            count++;
            from += token.length();
        }
        return count;
    }
}
