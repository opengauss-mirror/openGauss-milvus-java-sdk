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

import io.milvus.v2.service.collection.request.DescribeCollectionReq;
import io.milvus.v2.service.collection.request.TruncateCollectionReq;
import io.milvus.v2.service.index.request.DescribeIndexReq;
import io.milvus.v2.service.partition.request.CreatePartitionReq;
import io.milvus.v2.service.vector.request.AnnSearchReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.HybridSearchReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.BaseVector;
import io.milvus.v2.service.vector.request.data.EmbeddedText;
import io.milvus.v2.service.vector.request.ranker.RRFRanker;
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
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Verifies real native BM25 plans and source/corpus restoration after actual server SQL failures.
 *
 * @since 0.1.0
 */
public class Bm25IT {
    @Test
    public void actualSdkStatementUsesTheOwnedNativeTextIndex() throws Exception {
        String name = "bm25_plan";
        SearchSqlTrace trace = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(trace);
                Connection observer = IntegrationSupport.observer()) {
            prepare(client, name);
            assertScores(client, name);
            observer.setAutoCommit(false);
            try (Statement settings = observer.createStatement()) {
                settings.execute("SET LOCAL enable_bm25_taat=on");
                settings.execute("SET LOCAL enable_bm25_global_idf=off");
            }
            String plan = trace.explain(observer, true);
            assertTrue(plan.contains("Index Scan"));
            assertTrue(plan.contains("_bm25_idx"));
            assertEquals(
                    "BM25",
                    client.describeIndex(
                                    DescribeIndexReq.builder()
                                            .collectionName(name)
                                            .indexName("text_index")
                                            .build())
                            .getIndexDescriptions()
                            .get(0)
                            .getProperties()
                            .get("adapter_execution"));
        }
    }

    @Test
    public void nativeCandidatesKeepPartitionFilterAndDeduplicateAfterWindow() {
        String name = "bm25_candidate_window";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            client.createCollection(FusionCases.legacyTextSchema(name));
            client.createPartition(CreatePartitionReq.builder().collectionName(name).partitionName("archive").build());
            seedCandidateWindowRows(client, name);
            loadTextIndex(client, name);

            List<BaseVector> single = Collections.singletonList(new EmbeddedText("database"));
            assertEquals(10, client.search(defaultSearchReq(name, single, "custom_key < 998", 10))
                    .getSearchResults().get(0).size());
            assertTrue(client.search(defaultSearchReq(name, single, "custom_key > 1000", 10))
                    .getSearchResults().get(0).isEmpty());
            String eligible = "custom_key >= 998";
            SearchReq offsetReq = defaultSearchReq(name, single, eligible, 1);
            offsetReq.setOffset(1);
            assertTrue(client.search(offsetReq).getSearchResults().get(0).isEmpty());

            List<BaseVector> queries = Arrays.asList(
                    new EmbeddedText("database"), new EmbeddedText("absentterm"));
            assertFilteredCandidates(client.search(defaultSearchReq(name, queries, eligible, 10)));
            AnnSearchReq route = SchemaDsl.annSearch("sparse", queries, 10, eligible);
            assertFilteredCandidates(client.hybridSearch(HybridSearchReq.builder()
                    .collectionName(name).partitionNames(Collections.singletonList("_default"))
                    .searchRequests(Collections.singletonList(route)).limit(10)
                    .ranker(RRFRanker.builder().k(60).build()).build()));
        }
    }

    private static void seedCandidateWindowRows(OpenGaussMilvusClient client, String name) {
        List<JsonObject> rows = new ArrayList<>();
        String padded = "database " + String.join("", Collections.nCopies(32, "word "));
        for (long key = 0; key < 997; key++) {
            rows.add(FusionCases.legacyTextRow(key, padded));
        }
        rows.add(FusionCases.legacyTextRow(998L, "database"));
        rows.add(FusionCases.legacyTextRow(998L, "database"));
        rows.add(FusionCases.legacyTextRow(999L, "database other words"));
        client.insert(InsertReq.builder().collectionName(name).data(rows).build());
        client.insert(InsertReq.builder().collectionName(name).partitionName("archive")
                .data(Collections.singletonList(FusionCases.legacyTextRow(1000L, "database"))).build());
    }

    private static SearchReq defaultSearchReq(
            String name, List<BaseVector> queries, String filter, int limit) {
        return SearchReq.builder()
                .collectionName(name)
                .annsField("sparse")
                .data(queries)
                .partitionNames(Collections.singletonList("_default"))
                .filter(filter)
                .limit(limit)
                .build();
    }

    private static void assertFilteredCandidates(SearchResp response) {
        List<List<SearchResp.SearchResult>> groups = response.getSearchResults();
        assertEquals(2, groups.size());
        assertEquals(2, groups.get(0).size());
        assertEquals(998L, groups.get(0).get(0).getId());
        assertEquals(999L, groups.get(0).get(1).getId());
        assertTrue(groups.get(1).isEmpty());
    }

    @Test
    public void externalDependencyGuardRollsBackSourceAndKeepsScores() throws Exception {
        String name = "bm25_dependency";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            prepare(client, name);
            String corpus = InsertIT.physical(name) + "_bm25";
            sql.execute(
                    "CREATE VIEW bm25_external_view AS SELECT \"_og_text\" FROM \"" + corpus + "\"");
            try {
                OpenGaussMilvusException failed =
                        assertThrows(
                                OpenGaussMilvusException.class,
                                () ->
                                        client.insert(
                                                InsertReq.builder()
                                                        .collectionName(name)
                                                        .data(
                                                                Collections.singletonList(
                                                                        FusionCases.legacyTextRow(
                                                                                4L, "database")))
                                                        .build()));
                assertEquals("2BP01", failed.getSqlState());
                assertEquals("rolled_back", failed.getCommitOutcome());
                assertTrue(
                        client.get(
                                        GetReq.builder()
                                                .collectionName(name)
                                                .ids(Collections.singletonList(4L))
                                                .build())
                                .getQueryResults()
                                .isEmpty());
                assertScores(client, name);
                try (ResultSet rows = sql.executeQuery("SELECT count(*) FROM bm25_external_view")) {
                    rows.next();
                    assertEquals(3L, rows.getLong(1));
                }
            } finally {
                sql.execute("DROP VIEW bm25_external_view");
            }
        }
    }

    @Test
    public void serverErrorBeforeCommitRestoresACompletedCorpusRebuild() throws Exception {
        String name = "bm25_commit_rollback";
        SearchSqlTrace trace = new SearchSqlTrace();
        AtomicBoolean isArmed = new AtomicBoolean();
        AtomicLong rebuiltRows = new AtomicLong();
        try (OpenGaussMilvusClient client = TestConnections.client(trace)) {
            prepare(client, name);
            String corpus = InsertIT.physical(name) + "_bm25";
            failBeforeCommit(trace, corpus, isArmed, rebuiltRows);
            isArmed.set(true);
            OpenGaussMilvusException failed =
                    assertThrows(
                            OpenGaussMilvusException.class,
                            () ->
                                    client.insert(
                                            InsertReq.builder()
                                                    .collectionName(name)
                                                    .data(
                                                            Collections.singletonList(
                                                                    FusionCases.legacyTextRow(
                                                                            4L, "database")))
                                                    .build()));
            assertEquals(4L, rebuiltRows.get());
            assertEquals("22012", failed.getSqlState());
            assertEquals("unknown", failed.getCommitOutcome());
            assertFalse(client.isClosed());
            assertScores(client, name);
        }
        try (OpenGaussMilvusClient reopened = IntegrationSupport.client()) {
            assertTrue(
                    reopened.get(
                                    GetReq.builder()
                                            .collectionName(name)
                                            .ids(Collections.singletonList(4L))
                                            .build())
                            .getQueryResults()
                            .isEmpty());
            assertScores(reopened, name);
        }
    }

    @Test
    public void truncatingATextCollectionKeepsItsFunctionAndEmptyNativeIndex() {
        String name = "bm25_empty";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            prepare(client, name);
            client.truncateCollection(TruncateCollectionReq.builder().collectionName(name).build());
            assertTrue(hits(client, name).isEmpty());
            int fnCount = client.describeCollection(
                    DescribeCollectionReq.builder().collectionName(name).build())
                    .getCollectionSchema().getFunctionList().size();
            assertEquals(1, fnCount);
            long idxId = client.describeIndex(
                    DescribeIndexReq.builder().collectionName(name).indexName("text_index").build())
                    .getIndexDescriptions().get(0).getId();
            assertTrue(idxId > 0L);
            client.insert(InsertReq.builder().collectionName(name)
                    .data(Collections.singletonList(FusionCases.legacyTextRow(4L, "database"))).build());
            assertEquals(4L, hits(client, name).get(0).getId());
        }
    }

    static void prepare(OpenGaussMilvusClient client, String name) {
        client.createCollection(FusionCases.legacyTextSchema(name));
        client.insert(InsertReq.builder().collectionName(name).data(Arrays.asList(
                FusionCases.legacyTextRow(1L, "database vector search"),
                FusionCases.legacyTextRow(2L, "database transaction"),
                FusionCases.legacyTextRow(3L, "unrelated text"))).build());
        loadTextIndex(client, name);
    }

    private static void loadTextIndex(OpenGaussMilvusClient client, String name) {
        client.createIndex(SchemaDsl.createIndexReq(name, SchemaDsl.bm25Index("sparse", "text_index", null)));
        SchemaDsl.load(client, name);
    }

    static List<SearchResp.SearchResult> hits(OpenGaussMilvusClient client, String name) {
        SearchReq req = SchemaDsl.singleVectorSearch(name, "sparse", new EmbeddedText("database"), 3);
        req.setOutputFields(Collections.singletonList("text"));
        return client.search(req).getSearchResults().get(0);
    }

    static void assertScores(OpenGaussMilvusClient client, String name) {
        List<SearchResp.SearchResult> hits = hits(client, name);
        assertEquals(2, hits.size());
        assertEquals(2L, hits.get(0).getId());
        assertEquals(1L, hits.get(1).getId());
        assertEquals(0.49917626F, hits.get(0).getScore(), 0.00001F);
        assertEquals(0.4208172F, hits.get(1).getScore(), 0.00001F);
    }

    private static void failBeforeCommit(
            SearchSqlTrace trace, String corpus, AtomicBoolean isArmed, AtomicLong rebuiltRows) {
        trace.beforeCommit(
                connection -> {
                    if (isArmed.compareAndSet(true, false)) {
                        try (Statement sql = connection.createStatement();
                                ResultSet rows =
                                        sql.executeQuery(
                                                "SELECT count(*) FROM \"" + corpus + "\"")) {
                            rows.next();
                            rebuiltRows.set(rows.getLong(1));
                        }
                        try (Statement sql = connection.createStatement()) {
                            sql.execute("SELECT 1/0");
                        }
                    }
                });
    }
}
