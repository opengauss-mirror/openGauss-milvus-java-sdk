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

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.GetLoadStateReq;
import io.milvus.v2.service.index.request.DropIndexReq;
import io.milvus.v2.service.index.request.ListIndexesReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.SearchResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;

import java.sql.Connection;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Verifies independently indexed vector fields and native text corpora on the same real collection.
 *
 * @since 0.1.0
 */
public class MultiVectorIT {
    @Test
    public void independentFieldsCanBeLoadedSearchedAndRemovedByName() {
        String name = "multi_vector_search";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            client.createCollection(schema(name));
            client.insert(InsertReq.builder().collectionName(name).data(rows()).build());
            client.createIndex(SchemaDsl.createIndexReq(name, denseIndex("dense_a"), denseIndex("dense_b")));
            SchemaDsl.load(client, name);
            SearchReq ambiguous = SearchReq.builder()
                    .collectionName(name)
                    .data(Collections.singletonList(new FloatVec(Arrays.asList(0F, 0F))))
                    .build();
            assertThrows(OpenGaussMilvusException.class, () -> client.search(ambiguous));
            SchemaDsl.release(client, name);
            client.dropIndex(DropIndexReq.builder().collectionName(name).fieldName("dense_b").build());
            assertEquals(Collections.singletonList("dense_a"),
                    client.listIndexes(ListIndexesReq.builder().collectionName(name).build()));
            assertThrows(OpenGaussMilvusException.class, () -> SchemaDsl.load(client, name));
            restoreSecondIndex(client, name);
        }
    }

    @Test
    public void completeInitialIndexesAndAdmissionPersistAcrossConnections() {
        String name = "multi_vector_initial_complete";
        try (OpenGaussMilvusClient writer = IntegrationSupport.client()) {
            CreateCollectionReq request = schema(name);
            request.setIndexParams(Arrays.asList(denseIndex("dense_a"), denseIndex("dense_b")));
            writer.createCollection(request);
            writer.insert(InsertReq.builder().collectionName(name).data(rows()).build());
        }
        try (OpenGaussMilvusClient reader = IntegrationSupport.client()) {
            assertEquals(Arrays.asList("dense_a", "dense_b"),
                    reader.listIndexes(ListIndexesReq.builder().collectionName(name).build()));
            assertTrue(reader.getLoadState(GetLoadStateReq.builder().collectionName(name).build()));
            assertEquals(1L, denseHits(reader, name, "dense_a", 2).get(0).getId());
            assertEquals(4L, denseHits(reader, name, "dense_b", 3).get(0).getId());
        }
    }

    @Test
    public void aTextCorpusSurvivesDenseSearchAndSubsequentSourceWrites() {
        String name = "multi_vector_text";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            CreateCollectionReq request = FusionCases.legacyTextSchema(name);
            request.getCollectionSchema().addField(SchemaDsl.floatVecField("dense_a", 2));
            client.createCollection(request);
            insertDenseTextRow(client, name, 1L, "database", "[0,0]");
            client.createIndex(SchemaDsl.createIndexReq(
                    name,
                    SchemaDsl.hnswIndex("dense_a", null, IndexParam.MetricType.L2, null),
                    SchemaDsl.bm25Index("sparse", null, null)));
            SchemaDsl.load(client, name);
            assertEquals(1L, Bm25IT.hits(client, name).get(0).getId());
            insertDenseTextRow(client, name, 2L, "database database", "[1,0]");
            assertEquals(2, Bm25IT.hits(client, name).size());
            assertEquals(1L, denseHits(client, name, "dense_a", 2).get(0).getId());
        }
    }

    private static void insertDenseTextRow(
            OpenGaussMilvusClient client, String name, long id, String text, String vecJson) {
        JsonObject row = FusionCases.legacyTextRow(id, text);
        row.add("dense_a", JsonParser.parseString(vecJson));
        client.insert(InsertReq.builder().collectionName(name).data(Collections.singletonList(row)).build());
    }

    @Test
    public void rejectedMultiIndexPublicationRollsBackEveryPhysicalIndex() throws Exception {
        String name = "multi_vector_rollback";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            client.createCollection(schema(name));
            String table = InsertIT.physical(name);
            sql.execute("ALTER TABLE _og_milvus_java_collections ADD CONSTRAINT reject_multi_index"
                    + " CHECK (collection_name <> 'multi_vector_rollback' OR indexes='[]')");
            try {
                OpenGaussMilvusException failure = assertThrows(OpenGaussMilvusException.class,
                        () -> client.createIndex(SchemaDsl.createIndexReq(name, physicalIndexes())));
                assertEquals("23514", failure.getSqlState());
                assertTrue(client.listIndexes(ListIndexesReq.builder().collectionName(name).build()).isEmpty());
                try (ResultSet rows = sql.executeQuery(
                        "SELECT count(*) FROM pg_index i JOIN pg_class c ON c.oid=i.indexrelid"
                                + " WHERE i.indrelid='" + table + "'::regclass"
                                + " AND c.relname LIKE '_og_mj_idx_%'")) {
                    rows.next();
                    assertEquals(0L, rows.getLong(1));
                }
            } finally {
                sql.execute("ALTER TABLE _og_milvus_java_collections DROP CONSTRAINT reject_multi_index");
            }
        }
    }

    static CreateCollectionReq schema(String name) {
        CreateCollectionReq.CollectionSchema schema =
                CreateCollectionReq.CollectionSchema.builder().enableDynamicField(false).build();
        schema.addField(SchemaDsl.int64Pk("custom_key"));
        schema.addField(SchemaDsl.floatVecField("dense_a", 2));
        schema.addField(SchemaDsl.floatVecField("dense_b", 3));
        return CreateCollectionReq.builder().collectionName(name).collectionSchema(schema).build();
    }

    static List<JsonObject> rows() {
        List<JsonObject> rows = new ArrayList<>();
        for (int key = 1; key <= 4; key++) {
            JsonObject row = new JsonObject();
            row.addProperty("custom_key", key);
            row.add("dense_a", JsonParser.parseString("[" + (key - 1) + ",0]"));
            row.add("dense_b", JsonParser.parseString("[" + (4 - key) + ",0,0]"));
            rows.add(row);
        }
        return rows;
    }

    static IndexParam denseIndex(String field) {
        return SchemaDsl.flatIndex(field, field, IndexParam.MetricType.L2);
    }

    private static List<SearchResp.SearchResult> denseHits(
            OpenGaussMilvusClient client, String name, String field, int dimensions) {
        List<Float> zero = new ArrayList<>(Collections.nCopies(dimensions, 0F));
        return client.search(SchemaDsl.singleVectorSearch(name, field, new FloatVec(zero), 4))
                .getSearchResults().get(0);
    }

    private static void restoreSecondIndex(OpenGaussMilvusClient client, String name) {
        client.createIndex(SchemaDsl.createIndexReq(name, denseIndex("dense_b")));
        SchemaDsl.load(client, name);
        assertEquals(4L, denseHits(client, name, "dense_b", 3).get(0).getId());
    }

    private static List<IndexParam> physicalIndexes() {
        return Arrays.asList(
                SchemaDsl.hnswIndex("dense_a", null, IndexParam.MetricType.L2, null),
                SchemaDsl.hnswIndex("dense_b", null, IndexParam.MetricType.L2, null));
    }
}
