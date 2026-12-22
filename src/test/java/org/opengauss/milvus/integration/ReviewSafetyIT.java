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
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.DescribeCollectionReq;
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.collection.request.HasCollectionReq;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.index.request.DescribeIndexReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.EmbeddedText;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.SearchResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.TestConnections;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Protects controlled external relations from accidental adoption and destructive maintenance.
 *
 * @since 0.1.0
 */
public class ReviewSafetyIT {
    @Test
    public void describedSchemaCanCreateAnotherCollection() throws Exception {
        String source = "review_described_schema";
        String target = "review_described_schema_copy";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            client.createCollection(SchemaTest.request(source, DataType.Int64, false));
            CreateCollectionReq.CollectionSchema described = client.describeCollection(
                    DescribeCollectionReq.builder().collectionName(source).build()).getCollectionSchema();
            org.junit.Assert.assertNull(described.getExternalSpec());
            client.createCollection(CreateCollectionReq.builder().collectionName(target)
                    .collectionSchema(described).build());
            assertTrue(client.hasCollection(HasCollectionReq.builder().collectionName(target).build()));
        }
    }

    @Test
    public void analyzePreservesUtilityRejectionWhenGuardRollbackAlsoFails() throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        String name = "review_analyze_guard_rollback";
        try (OpenGaussMilvusClient client = TestConnections.client(source)) {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            SearchSqlTrace.ConnectionProbe primary = source.latestConnectionProbe();
            source.beforeUtilityExecute(connection -> {
                try (Statement fault = connection.createStatement()) {
                    fault.execute("SELECT 1/0");
                }
            });
            source.beforeRollback(connection -> {
                if (primary.observes(connection)) {
                    throw new java.sql.SQLException("injected guard rollback failure", "08006");
                }
            });
            OpenGaussMilvusException error = assertThrows(OpenGaussMilvusException.class,
                    () -> client.analyzeCollection(name));
            assertEquals("22012", error.getSqlState());
            assertEquals("rolled_back", error.getCommitOutcome());
            assertTrue(error.getSuppressed().length > 0);
            assertFalse(client.isClosed());
            assertTrue(client.hasCollection(HasCollectionReq.builder().collectionName(name).build()));
        }
    }

    @Test
    public void unknownAnalyzeTerminatesUtilityBeforeGuardRollback() throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        String name = "review_analyze_unknown_cleanup";
        List<String> events = new ArrayList<>();
        try (OpenGaussMilvusClient client = TestConnections.client(source)) {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            SearchSqlTrace.ConnectionProbe primary = source.latestConnectionProbe();
            source.beforeUtilityExecute(connection -> {
                events.add("execute");
                throw new java.sql.SQLException("secret utility receipt", "08007");
            });
            source.beforeClose(connection -> {
                if (!primary.observes(connection)) {
                    events.add("return utility");
                    if (events.size() == 2) {
                        throw new IllegalStateException("secret utility return");
                    }
                }
            });
            source.beforeRollback(connection -> {
                if (primary.observes(connection)) {
                    assertTrue(source.latestConnectionProbe().isClosed());
                    events.add("rollback guard");
                }
            });
            OpenGaussMilvusException failed = assertThrows(OpenGaussMilvusException.class,
                    () -> client.analyzeCollection(name));
            assertEquals("08007", failed.getSqlState());
            assertEquals("unknown", failed.getCommitOutcome());
            assertEquals(Arrays.asList("execute", "return utility", "rollback guard"),
                    events);
            assertEquals(1, failed.getSuppressed().length);
            OpenGaussMilvusException cleanup =
                    OpenGaussMilvusException.class.cast(failed.getSuppressed()[0]);
            assertEquals("ANALYZE connection cleanup failed", cleanup.getMessage());
            assertFalse(cleanup.getCause().toString().contains("secret utility return"));
            assertTrue(source.latestConnectionProbe().isClosed());
            assertTrue(client.hasCollection(HasCollectionReq.builder().collectionName(name).build()));
        }
    }

    @Test
    public void analyzeGuardsAgainstTableRenameAndTerminatesFailedUtility() throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        String name = "review_analyze_guard";
        try (OpenGaussMilvusClient client = TestConnections.client(source);
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            client.insert(InsertReq.builder().collectionName(name)
                    .data(Collections.singletonList(InsertIT.row(1, "original"))).build());
            SearchSqlTrace.ConnectionProbe primary = source.latestConnectionProbe();
            String table = InsertIT.physical(name);
            sql.execute("SET lockwait_timeout = '200ms'");
            java.util.concurrent.atomic.AtomicBoolean blocked = new java.util.concurrent.atomic.AtomicBoolean();
            source.beforePrepare((connection, command) -> {
                if (command.startsWith("ANALYZE ")) {
                    assertTrue(!primary.observes(connection));
                    assertThrows(java.sql.SQLException.class,
                            () -> sql.execute("ALTER TABLE " + quote(table) + " RENAME TO forbidden_rename"));
                    blocked.set(true);
                }
            });
            java.util.concurrent.atomic.AtomicInteger closes = new java.util.concurrent.atomic.AtomicInteger();
            source.beforeClose(connection -> {
                if (!primary.observes(connection) && closes.getAndIncrement() == 0) {
                    throw new IllegalStateException("injected utility pool return failure");
                }
            });
            OpenGaussMilvusException failed = assertThrows(OpenGaussMilvusException.class,
                    () -> client.analyzeCollection(name));
            assertTrue(blocked.get());
            assertEquals("committed", failed.getCommitOutcome());
            assertEquals(OpenGaussMilvusException.STAGE_ANALYZE, failed.getStage());
            SearchSqlTrace.ConnectionProbe utility = source.latestConnectionProbe();
            assertTrue(utility.isClosed());
            assertEquals(1L, scalar(sql, "SELECT count(*) FROM " + quote(table)));
            assertTrue(client.hasCollection(HasCollectionReq.builder().collectionName(name).build()));
            client.close();
            assertEquals(1, closes.get());
            assertTrue(utility.isClosed());
        }
    }

    @Test
    public void annParameterDriftIsRejectedBeforeDescriptionLoadingAndSearch() throws Exception {
        String name = "review_ann_options";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            prepareAnn(client, name);
            String index = indexName(sql, InsertIT.physical(name));
            sql.execute("ALTER INDEX " + quote(index) + " SET (ef_construction=65)");
            assertRejected(client, name);
            assertEquals(
                    1L,
                    scalar(
                            sql,
                            "SELECT count(*) FROM pg_class WHERE oid='" + index + "'::regclass"));
        }
    }

    @Test
    public void competingAnnIndexIsRejectedWithoutRemovingTheExternalIndex() throws Exception {
        String name = "review_ann_competing";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            prepareAnn(client, name);
            sql.execute(
                    "CREATE INDEX review_external_ann ON "
                            + quote(InsertIT.physical(name))
                            + " USING hnsw (f101 vector_l2_ops) WITH(m=8,ef_construction=64)");
            assertRejected(client, name);
            DropCollectionReq drop = DropCollectionReq.builder().collectionName(name).build();
            assertEquals(1L, scalar(sql,
                    "SELECT count(*) FROM pg_class WHERE oid='review_external_ann'::regclass"));
            String table = InsertIT.physical(name);
            sql.execute("CREATE INDEX review_external_attached ON " + quote(table) + " (_og_row_id)");
            sql.execute("CREATE TABLE review_ann_independent (value INTEGER)");
            sql.execute("INSERT INTO review_ann_independent VALUES (19)");
            client.dropCollection(drop);
            assertFalse(client.hasCollection(HasCollectionReq.builder().collectionName(name).build()));
            assertEquals(19L, scalar(sql, "SELECT value FROM review_ann_independent"));
            sql.execute("DROP TABLE review_ann_independent");
            assertEquals(0L, scalar(sql, "SELECT count(*) FROM pg_class WHERE relname='" + table + "'"));
        }
    }

    @Test
    public void bm25RebuildAllowsOrdinaryCorpusIndexAndPublishesText() throws Exception {
        String name = "review_bm25_attached";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            Bm25IT.prepare(client, name);
            String storage = InsertIT.physical(name);
            String corpus = storage + "_bm25";
            assertEquals(3L, scalar(sql, "SELECT count(*) FROM " + quote(storage)));
            sql.execute("CREATE INDEX review_external_btree ON " + quote(corpus) + " (_og_row_id)");
            client.insert(InsertReq.builder().collectionName(name).data(Collections.singletonList(
                    FusionCases.legacyTextRow(9L, "external guard"))).build());
            assertEquals(4L, scalar(sql, "SELECT count(*) FROM " + quote(storage)));
            List<SearchResp.SearchResult> hits = client.search(SearchReq.builder().collectionName(name)
                    .annsField("sparse").data(Collections.singletonList(new EmbeddedText("external guard")))
                    .limit(1).outputFields(Collections.singletonList("text")).build()).getSearchResults().get(0);
            assertEquals(1, hits.size());
            assertEquals(9L, hits.get(0).getId());
            assertTrue(hits.get(0).getScore() > 0F);
            assertEquals("external guard", hits.get(0).getEntity().get("text"));
            client.dropCollection(DropCollectionReq.builder().collectionName(name).build());
            assertEquals(0L, scalar(sql, "SELECT count(*) FROM pg_class WHERE relname='" + corpus + "'"));
            assertEquals(0L, scalar(sql, "SELECT count(*) FROM pg_class WHERE relname='" + storage + "'"));
            assertFalse(client.hasCollection(HasCollectionReq.builder().collectionName(name).build()));
        }
    }

    private static void prepareAnn(OpenGaussMilvusClient client, String name) {
        client.createCollection(SchemaTest.request(name, DataType.Int64, false));
        client.createIndex(AnnIT.index(name, IndexParam.IndexType.HNSW, IndexParam.MetricType.L2));
        client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
    }

    private static void assertRejected(OpenGaussMilvusClient client, String name) {
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        client.describeIndex(
                                DescribeIndexReq.builder()
                                        .collectionName(name)
                                        .indexName("search_index")
                                        .build()));
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        client.loadCollection(
                                LoadCollectionReq.builder().collectionName(name).build()));
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        client.search(
                                SearchReq.builder()
                                        .collectionName(name)
                                        .data(
                                                Collections.singletonList(
                                                        new FloatVec(Arrays.asList(0F, 0F))))
                                        .limit(1)
                                        .build()));
    }

    private static String quote(String name) {
        return "\"" + name.replace("\"", "\"\"") + "\"";
    }

    private static String indexName(Statement sql, String table) throws Exception {
        try (ResultSet rows =
                sql.executeQuery(
                        "SELECT c.relname FROM pg_index i JOIN pg_class c ON c.oid=i.indexrelid"
                                + " JOIN pg_am a ON a.oid=c.relam WHERE i.indrelid='"
                                + table
                                + "'::regclass AND a.amname='hnsw'")) {
            assertTrue(rows.next());
            return rows.getString(1);
        }
    }

    private static long scalar(Statement sql, String command) throws Exception {
        try (ResultSet rows = sql.executeQuery(command)) {
            assertTrue(rows.next());
            return rows.getLong(1);
        }
    }
}
