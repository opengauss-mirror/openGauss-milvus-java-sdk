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
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import com.google.gson.JsonObject;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.GetLoadStateReq;
import io.milvus.v2.service.collection.request.HasCollectionReq;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.collection.request.ReleaseCollectionReq;
import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.index.request.DescribeIndexReq;
import io.milvus.v2.service.index.request.DropIndexReq;
import io.milvus.v2.service.index.request.ListIndexesReq;
import io.milvus.v2.service.index.response.DescribeIndexResp;
import io.milvus.v2.service.vector.response.SearchResp;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.FloatVec;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Verifies real ANN plans, owned identities, and transactional physical DDL rollback.
 *
 * @since 0.1.0
 */
public class AnnIT {
    @Test
    public void legacyUnpartitionedAnnRollsBackAndSupportsLaterPartitions() throws Exception {
        String name = "ann_create_rollback";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            String table = InsertIT.physical(name);
            sql.execute("ALTER TABLE " + table + " DROP COLUMN __partition");
            sql.execute("UPDATE _og_milvus_java_collections SET definition="
                    + "jsonb_set(definition::jsonb, '{sql}', (definition::jsonb->'sql') - 'partitions')::text"
                    + " WHERE collection_name='" + name + "'");
            sql.execute(
                    "ALTER TABLE _og_milvus_java_collections ADD CONSTRAINT reject_ann_create CHECK"
                            + " (collection_name <> 'ann_create_rollback' OR indexes='[]')");
            try {
                OpenGaussMilvusException failed =
                        assertThrows(
                                OpenGaussMilvusException.class,
                                () ->
                                        client.createIndex(
                                                index(
                                                        name,
                                                        IndexParam.IndexType.HNSW,
                                                        IndexParam.MetricType.L2)));
                assertEquals("23514", failed.getSqlState());
                assertEquals(
                        0L,
                        scalar(
                                sql,
                                "SELECT count(*) FROM pg_attribute WHERE attrelid='"
                                        + table
                                        + "'::regclass AND attname='__partition' AND NOT"
                                        + " attisdropped"));
                assertEquals(0L, indexCount(sql, table));
                assertTrue(
                        client.listIndexes(ListIndexesReq.builder().collectionName(name).build())
                                .isEmpty());
            } finally {
                sql.execute(
                        "ALTER TABLE _og_milvus_java_collections DROP CONSTRAINT"
                                + " reject_ann_create");
            }
            client.createIndex(index(name, IndexParam.IndexType.HNSW, IndexParam.MetricType.L2));
            assertEquals(1L, indexCount(sql, table));
            verifyQueryAndLaterPartition(client, name);
        }
    }

    private static void verifyQueryAndLaterPartition(OpenGaussMilvusClient client, String name) {
        client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
        assertTrue(client.query(io.milvus.v2.service.vector.request.QueryReq.builder()
                .collectionName(name).filter("custom_key >= 0").build()).getQueryResults().isEmpty());
        client.createPartition(io.milvus.v2.service.partition.request.CreatePartitionReq.builder()
                .collectionName(name).partitionName("later").build());
        assertTrue(client.hasPartition(io.milvus.v2.service.partition.request.HasPartitionReq.builder()
                .collectionName(name).partitionName("later").build()));
    }

    @Test
    public void failedDropRestoresPhysicalIdentityAndLoadedDropsAreRejected() throws Exception {
        String name = "ann_drop_rollback";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            client.createIndex(index(name, IndexParam.IndexType.HNSW, IndexParam.MetricType.L2));
            long identity = identity(client, name);
            client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
            assertThrows(OpenGaussMilvusException.class, () -> client.dropIndex(drop(name)));
            client.releaseCollection(ReleaseCollectionReq.builder().collectionName(name).build());
            sql.execute(
                    "ALTER TABLE _og_milvus_java_collections ADD CONSTRAINT reject_ann_drop CHECK"
                            + " (collection_name <> 'ann_drop_rollback' OR indexes<>'[]')");
            try {
                OpenGaussMilvusException failed =
                        assertThrows(
                                OpenGaussMilvusException.class, () -> client.dropIndex(drop(name)));
                assertEquals("23514", failed.getSqlState());
                assertEquals(identity, identity(client, name));
                assertEquals(1L, indexCount(sql, InsertIT.physical(name)));
            } finally {
                sql.execute(
                        "ALTER TABLE _og_milvus_java_collections DROP CONSTRAINT reject_ann_drop");
            }
            client.dropIndex(drop(name));
            assertTrue(
                    client.listIndexes(ListIndexesReq.builder().collectionName(name).build())
                            .isEmpty());
        }
    }

    @Test
    public void alteredOwnershipIsRejectedWithoutDroppingTheExternalStructure() throws Exception {
        String name = "ann_owner";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            client.createIndex(index(name, IndexParam.IndexType.HNSW, IndexParam.MetricType.L2));
            String physical;
            String marker;
            try (ResultSet rows =
                    sql.executeQuery(
                            "SELECT c.relname,obj_description(c.oid,'pg_class') FROM pg_index i"
                                    + " JOIN pg_class c ON c.oid=i.indexrelid JOIN pg_am a ON"
                                    + " a.oid=c.relam WHERE a.amname='hnsw' AND i.indrelid='"
                                    + InsertIT.physical(name)
                                    + "'::regclass")) {
                assertTrue(rows.next());
                physical = rows.getString(1);
                marker = rows.getString(2);
            }
            sql.execute("COMMENT ON INDEX \"" + physical + "\" IS 'external'");
            assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            client.listIndexes(
                                    ListIndexesReq.builder().collectionName(name).build()));
            assertThrows(OpenGaussMilvusException.class, () -> client.dropIndex(drop(name)));
            assertLoadOwnership(client, name);
            assertEquals(1L, indexCount(sql, InsertIT.physical(name)));
            sql.execute("COMMENT ON INDEX \"" + physical + "\" IS '" + marker + "'");
            assertTrue(identity(client, name) > 0L);
        }
    }

    private static void assertLoadOwnership(OpenGaussMilvusClient client, String name) {
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        client.loadCollection(
                                LoadCollectionReq.builder().collectionName(name).build()));
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        client.loadPartitions(
                                io.milvus.v2.service.partition.request.LoadPartitionsReq.builder()
                                        .collectionName(name)
                                        .partitionNames(Collections.singletonList("_default"))
                                        .build()));
        assertEquals(
                Boolean.FALSE,
                client.getLoadState(
                        io.milvus.v2.service.collection.request.GetLoadStateReq.builder()
                                .collectionName(name)
                                .build()));
    }

    @Test
    public void actualSdkAnnPlansReportRecallSeparatelyFromReturnedScores() throws Exception {
        List<IndexParam.IndexType> algorithms =
                Arrays.asList(IndexParam.IndexType.HNSW, IndexParam.IndexType.IVF_FLAT);
        for (IndexParam.IndexType type : algorithms) {
            String name = "ann_plan_" + type.name();
            SearchSqlTrace trace = new SearchSqlTrace();
            try (OpenGaussMilvusClient client = TestConnections.client(trace);
                    Connection observer = IntegrationSupport.observer();
                    Statement sql = observer.createStatement()) {
                client.createCollection(SchemaTest.request(name, DataType.Int64, false));
                client.insert(InsertReq.builder().collectionName(name).data(rows()).build());
                client.createIndex(index(name, type, IndexParam.MetricType.L2));
                client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
                String table = InsertIT.physical(name);
                sql.execute("ANALYZE \"" + table + "\"");
                List<io.milvus.v2.service.vector.response.SearchResp.SearchResult> hits =
                        client.search(
                                        SearchReq.builder()
                                                .collectionName(name)
                                                .data(
                                                        Collections.singletonList(
                                                                new FloatVec(
                                                                        Arrays.asList(
                                                                                513.25F, 1F))))
                                                .limit(10)
                                                .build())
                                .getSearchResults()
                                .get(0);
                assertRecallAndScores(type, hits);
                String natural = trace.explain(observer, false);
                assertFalse(natural.isEmpty());
                String forced = trace.explain(observer, true);
                assertTrue(forced.contains("Ann Index Scan"));
                assertTrue(forced.contains("_og_mj_idx_"));
            }
        }
    }

    @Test
    public void initialHnswCreatesALoadedSearchableCollection() {
        String name = "ann_initial";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            CreateCollectionReq request = SchemaTest.request(name, DataType.Int64, false);
            request.setIndexParams(
                    index(name, IndexParam.IndexType.HNSW, IndexParam.MetricType.L2).getIndexParams());
            client.createCollection(request);
            assertTrue(client.getLoadState(GetLoadStateReq.builder().collectionName(name).build()));
            DescribeIndexResp.IndexDesc description =
                    client.describeIndex(DescribeIndexReq.builder().collectionName(name)
                                    .indexName("search_index").build())
                            .getIndexDescriptions().get(0);
            assertEquals(IndexParam.IndexType.HNSW, description.getIndexType());
            assertEquals(IndexParam.MetricType.L2, description.getMetricType());
            client.insert(
                    InsertReq.builder().collectionName(name)
                            .data(Collections.singletonList(InsertIT.row(1L, "initial"))).build());
            SearchResp.SearchResult hit =
                    client.search(
                                    SearchReq.builder().collectionName(name)
                                            .data(Collections.singletonList(new FloatVec(Arrays.asList(0F, 0F))))
                                            .limit(1).build())
                            .getSearchResults().get(0).get(0);
            assertEquals(1L, hit.getId());
            assertEquals(5F, hit.getScore(), 0F);
        }
    }

    @Test
    public void initialIndexFailureLeavesOnlyTheCommittedBaseCollection() throws Exception {
        String name = "ann_initial_fail";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            client.createCollection(
                    SchemaTest.request("ann_initial_anchor", DataType.Int64, false));
            long before =
                    scalar(sql, "SELECT count(*) FROM pg_tables WHERE schemaname=current_schema()");
            sql.execute(
                    "ALTER TABLE _og_milvus_java_collections ADD CONSTRAINT reject_initial_ann"
                            + " CHECK (collection_name <> 'ann_initial_fail' OR indexes='[]')");
            try {
                CreateCollectionReq request = SchemaTest.request(name, DataType.Int64, false);
                request.setIndexParams(
                        index(name, IndexParam.IndexType.HNSW, IndexParam.MetricType.L2)
                                .getIndexParams());
                OpenGaussMilvusException failed =
                        assertThrows(
                                OpenGaussMilvusException.class,
                                () -> client.createCollection(request));
                assertEquals("23514", failed.getSqlState());
                assertTrue(client.hasCollection(HasCollectionReq.builder().collectionName(name).build()));
                assertFalse(client.getLoadState(GetLoadStateReq.builder().collectionName(name).build()));
                assertTrue(client.listIndexes(ListIndexesReq.builder().collectionName(name).build()).isEmpty());
                assertEquals(0L, indexCount(sql, InsertIT.physical(name)));
                assertEquals(before + 1, scalar(
                        sql, "SELECT count(*) FROM pg_tables WHERE schemaname=current_schema()"));
            } finally {
                sql.execute(
                        "ALTER TABLE _og_milvus_java_collections DROP CONSTRAINT"
                                + " reject_initial_ann");
            }
            client.createIndex(index(name, IndexParam.IndexType.HNSW, IndexParam.MetricType.L2));
            client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
            assertTrue(client.getLoadState(GetLoadStateReq.builder().collectionName(name).build()));
        }
    }

    @Test
    public void automaticLoadFailureKeepsCommittedIndexWithoutReadAdmission() throws Exception {
        String name = "ann_initial_load_fail";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            client.createCollection(SchemaTest.request("ann_autoload_anchor", DataType.Int64, false));
            sql.execute("ALTER TABLE _og_milvus_java_collections ADD CONSTRAINT reject_initial_load"
                    + " CHECK (collection_name <> '" + name + "' OR NOT loaded)");
            try {
                CreateCollectionReq request = SchemaTest.request(name, DataType.Int64, false);
                request.setIndexParams(index(name, IndexParam.IndexType.HNSW, IndexParam.MetricType.L2)
                        .getIndexParams());
                OpenGaussMilvusException failure =
                        assertThrows(OpenGaussMilvusException.class, () -> client.createCollection(request));
                assertEquals("23514", failure.getSqlState());
                assertFalse(client.getLoadState(GetLoadStateReq.builder().collectionName(name).build()));
                assertEquals(1L, indexCount(sql, InsertIT.physical(name)));
                assertTrue(identity(client, name) > 0L);
            } finally {
                sql.execute("ALTER TABLE _og_milvus_java_collections DROP CONSTRAINT reject_initial_load");
            }
            client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
            assertTrue(client.getLoadState(GetLoadStateReq.builder().collectionName(name).build()));
        }
    }

    @Test
    public void initialIndexRejectsReplacementWithSameNameAndUpdatedMarker() throws Exception {
        String name = "ann_initial_replaced";
        SearchSqlTrace trace = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(trace);
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            client.createCollection(SchemaTest.request("ann_replacement_anchor", DataType.Int64, false));
            String displaced = "ann_initial_displaced";
            java.util.concurrent.atomic.AtomicBoolean replaced = new java.util.concurrent.atomic.AtomicBoolean();
            trace.afterCommit(connection -> {
                if (replaced.compareAndSet(false, true)) {
                    String table;
                    try (ResultSet rows = sql.executeQuery("SELECT definition FROM _og_milvus_java_collections"
                            + " WHERE collection_name='" + name + "'")) {
                        assertTrue(rows.next());
                        table = CollectionDefinition.fromJson(rows.getString(1)).getTableName();
                    }
                    sql.execute("ALTER TABLE \"" + table + "\" RENAME TO " + displaced);
                    sql.execute("CREATE TABLE \"" + table + "\" (sentinel INTEGER)");
                    long oid = scalar(sql, "SELECT '" + table + "'::regclass::oid::bigint");
                    sql.execute("COMMENT ON TABLE \"" + table + "\" IS 'openGauss Milvus Java storage "
                            + table + ":" + oid + "'");
                    sql.execute("INSERT INTO \"" + table + "\" (sentinel) VALUES (61)");
                }
            });
            CreateCollectionReq request = SchemaTest.request(name, DataType.Int64, false);
            request.setIndexParams(index(name, IndexParam.IndexType.HNSW, IndexParam.MetricType.L2)
                    .getIndexParams());
            OpenGaussMilvusException failure =
                    assertThrows(OpenGaussMilvusException.class, () -> client.createCollection(request));
            assertTrue(replaced.get());
            assertEquals("Collection identity changed after creating its storage", failure.getMessage());
            String table = InsertIT.physical(name);
            assertEquals(61L, scalar(sql, "SELECT sentinel FROM \"" + table + "\""));
            assertEquals(0L, indexCount(sql, displaced));
        }
    }

    private static void assertRecallAndScores(
            IndexParam.IndexType type,
            List<io.milvus.v2.service.vector.response.SearchResp.SearchResult> hits) {
        assertEquals(10, hits.size());
        java.util.Set<Long> actual = new java.util.HashSet<>();
        float previous = -1F;
        for (io.milvus.v2.service.vector.response.SearchResp.SearchResult hit : hits) {
            long key = Long.class.cast(hit.getId());
            assertTrue(actual.add(key));
            assertEquals(
                    Math.pow(
                            java.math.BigDecimal.valueOf(key)
                                    .subtract(new java.math.BigDecimal("513.25"))
                                    .doubleValue(),
                            2D),
                    hit.getScore().doubleValue(),
                    0.00001D);
            assertTrue(hit.getScore() >= previous);
            previous = hit.getScore();
        }
        java.util.Set<Long> exact =
                new java.util.HashSet<>(
                        Arrays.asList(513L, 514L, 512L, 515L, 511L, 516L, 510L, 517L, 509L, 518L));
        actual.retainAll(exact);
        double recall = actual.size() / 10D;
        ReportOutput.line(
                type + " boundary recall@10=" + recall + "; scores checked independently");
        ReportOutput.line("Exact best key=513; approximate best key=" + hits.get(0).getId());
    }

    private static List<JsonObject> rows() {
        List<JsonObject> result = new ArrayList<>();
        for (int key = 1; key <= 1024; key++) {
            JsonObject row = InsertIT.row(key, "synthetic");
            row.add("embedding", com.google.gson.JsonParser.parseString("[" + key + ",1]"));
            result.add(row);
        }
        return result;
    }

    static CreateIndexReq index(
            String name, IndexParam.IndexType type, IndexParam.MetricType metric) {
        Map<String, Object> options = new LinkedHashMap<>();
        if (type == IndexParam.IndexType.HNSW) {
            options.put("M", 8);
            options.put("efConstruction", 64);
        } else {
            options.put("nlist", 2);
        }
        return CreateIndexReq.builder()
                .collectionName(name)
                .indexParams(
                        Collections.singletonList(
                                IndexParam.builder()
                                        .fieldName("embedding")
                                        .indexName("search_index")
                                        .indexType(type)
                                        .metricType(metric)
                                        .extraParams(options)
                                        .build()))
                .build();
    }

    private static DropIndexReq drop(String name) {
        return DropIndexReq.builder().collectionName(name).indexName("search_index").build();
    }

    private static long identity(OpenGaussMilvusClient client, String name) {
        return client.describeIndex(
                        DescribeIndexReq.builder()
                                .collectionName(name)
                                .indexName("search_index")
                                .build())
                .getIndexDescriptions()
                .get(0)
                .getId();
    }

    private static long indexCount(Statement sql, String table) throws Exception {
        return scalar(
                sql,
                "SELECT count(*) FROM pg_index i JOIN pg_class c ON c.oid=i.indexrelid JOIN pg_am a"
                        + " ON a.oid=c.relam WHERE a.amname IN ('hnsw','ivfflat') AND i.indrelid='"
                        + table
                        + "'::regclass");
    }

    private static long scalar(Statement sql, String command) throws SQLException {
        try (ResultSet rows = sql.executeQuery(command)) {
            rows.next();
            return rows.getLong(1);
        }
    }
}
