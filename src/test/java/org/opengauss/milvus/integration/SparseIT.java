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

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.GetCollectionStatsReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.UpsertReq;
import io.milvus.v2.service.vector.response.SearchResp.SearchResult;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.Statement;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Checks actual sparse SQL rollback of logical zero entries and the search column.
 *
 * @since 0.1.0
 */
public class SparseIT {
    /**
     * Creates and cleans up the directory for sparse migration manifests.
     */
    @Rule
    public final TemporaryFolder migration = new TemporaryFolder();

    @Test
    public void sparseBuildRatioRejectsLossyConfigurationBeforeCreation() {
        for (IndexParam.IndexType type : new IndexParam.IndexType[] {
            IndexParam.IndexType.SPARSE_INVERTED_INDEX, IndexParam.IndexType.SPARSE_WAND
        }) {
            String name = "sparse_build_" + type.name().toLowerCase(java.util.Locale.ROOT);
            try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
                CreateCollectionReq schema = request(name);
                schema.getIndexParams().get(0).setIndexType(type);
                schema.getIndexParams().get(0).setExtraParams(Collections.singletonMap("drop_ratio_build", 0.2D));
                assertThrows(OpenGaussMilvusException.class, () -> client.createCollection(schema));
                schema.getIndexParams().get(0).setExtraParams(Collections.singletonMap("drop_ratio_build", 0D));
                client.createCollection(schema);
                assertEquals("0.0", client.describeIndex(
                        io.milvus.v2.service.index.request.DescribeIndexReq.builder()
                                .collectionName(name).indexName("embedding").build())
                        .getIndexDescByIndexName("embedding").getExtraParams().get("drop_ratio_build"));
                client.insert(InsertReq.builder().collectionName(name).data(Arrays.asList(
                        row(11, "first", "{\"0\":1,\"7\":2}"),
                        row(12, "second", "{\"7\":1}"))).build());
                client.loadCollection(io.milvus.v2.service.collection.request.LoadCollectionReq.builder()
                        .collectionName(name).build());
                java.util.SortedMap<Long, Float> query = new java.util.TreeMap<>();
                query.put(7L, 1F);
                List<SearchResult> hits = client.search(
                        io.milvus.v2.service.vector.request.SearchReq.builder().collectionName(name)
                                .data(Collections.singletonList(
                                        new io.milvus.v2.service.vector.request.data.SparseFloatVec(query)))
                                .limit(2).build()).getSearchResults().get(0);
                assertEquals(2, hits.size());
                assertEquals(11L, hits.get(0).getId());
                assertEquals(2F, hits.get(0).getScore(), 0F);
                assertEquals(12L, hits.get(1).getId());
                assertEquals(1F, hits.get(1).getScore(), 0F);
            }
        }
    }

    @Test
    public void explicitSparseExpansionPreservesRowsAndAdmitsLargerCoordinates() throws Exception {
        String name = "sparse_legacy_capacity";
        java.nio.file.Path manifest = migration.getRoot().toPath().resolve("capacity.json");
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            client.createCollection(request(name));
            client.insert(InsertReq.builder().collectionName(name)
                    .data(Collections.singletonList(row(1, "old", "{\"7\":2}"))).build());
            sql.execute("ALTER TABLE \"" + InsertIT.physical(name) + "\" ALTER COLUMN f101_sparse"
                    + " TYPE pg_catalog.sparsevec(8) USING"
                    + " regexp_replace(f101_sparse::text,'/[0-9]+$','/8')::pg_catalog.sparsevec(8)");
            sql.execute("UPDATE _og_milvus_collections SET definition=jsonb_set(definition::jsonb,"
                    + "'{sql,sparseCapacity,101}', '8'::jsonb)::text WHERE name='" + name + "'");
            org.junit.Assert.assertTrue(client.upgradeSparseField(name, "embedding"));
            org.junit.Assert.assertFalse(java.nio.file.Files.exists(manifest));
            java.nio.file.Files.write(manifest, new byte[] {25});
            assertThrows(OpenGaussMilvusException.class,
                    () -> client.upgradeSparseField(name, "embedding", manifest, false));
            assertEquals(25, java.nio.file.Files.readAllBytes(manifest)[0]);
            io.milvus.v2.service.collection.request.DescribeCollectionReq describe =
                    io.milvus.v2.service.collection.request.DescribeCollectionReq.builder()
                            .collectionName(name).build();
            assertEquals(Integer.valueOf(1), client.describeCollection(describe).getSchemaVersion());
            java.nio.file.Files.delete(manifest);
            org.junit.Assert.assertTrue(client.upgradeSparseField(name, "embedding", manifest, false));
            assertEquals(Integer.valueOf(2), client.describeCollection(describe).getSchemaVersion());
            org.junit.Assert.assertTrue(java.nio.file.Files.isRegularFile(manifest));
            if (manifest.getFileSystem().supportedFileAttributeViews().contains("posix")) {
                assertEquals("rw-------", java.nio.file.attribute.PosixFilePermissions.toString(
                        java.nio.file.Files.getPosixFilePermissions(manifest)));
            }
            org.junit.Assert.assertFalse(java.nio.file.Files.exists(
                    manifest.resolveSibling(manifest.getFileName().toString() + ".pending")));
            org.junit.Assert.assertFalse(client.upgradeSparseField(name, "embedding"));
            assertEquals(Integer.valueOf(2), client.describeCollection(describe).getSchemaVersion());
            client.insert(InsertReq.builder().collectionName(name)
                    .data(Collections.singletonList(row(2, "new", "{\"99\":3}"))).build());
            java.util.SortedMap<Long, Float> probe = new java.util.TreeMap<>();
            probe.put(99L, 1F);
            io.milvus.v2.service.vector.response.SearchResp result = client.search(
                    io.milvus.v2.service.vector.request.SearchReq.builder().collectionName(name)
                            .data(Collections.singletonList(
                                    new io.milvus.v2.service.vector.request.data.SparseFloatVec(probe)))
                            .limit(2).build());
            assertEquals(2L, result.getSearchResults().get(0).get(0).getId());
            assertEquals(1L, result.getSearchResults().get(0).get(1).getId());
        }
    }

    @Test
    public void sparseUpgradeManifestFollowsRollbackAndUnknownCommitOutcome() throws Exception {
        String name = "sparse_upgrade_commit_semantics";
        SearchSqlTrace trace = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = org.opengauss.milvus.TestConnections.client(trace);
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            client.createCollection(request(name));
            sql.execute("ALTER TABLE \"" + InsertIT.physical(name) + "\" ALTER COLUMN f101_sparse"
                    + " TYPE pg_catalog.sparsevec(8) USING"
                    + " regexp_replace(f101_sparse::text,'/[0-9]+$','/8')::pg_catalog.sparsevec(8)");
            sql.execute("UPDATE _og_milvus_collections SET definition=jsonb_set(definition::jsonb,"
                    + "'{sql,sparseCapacity,101}', '8'::jsonb)::text WHERE name='" + name + "'");
            trace.beforePrepare((connection, command) -> {
                if (command.startsWith("ALTER TABLE ")) {
                    throw new java.sql.SQLException("injected alter failure", "XX000");
                }
            });
            java.nio.file.Path rollbackManifest = migration.getRoot().toPath().resolve("sparse-rollback.json");
            OpenGaussMilvusException rolledBack = assertThrows(OpenGaussMilvusException.class,
                    () -> client.upgradeSparseField(name, "embedding", rollbackManifest, false));
            assertEquals("rolled_back", rolledBack.getCommitOutcome());
            org.junit.Assert.assertFalse(java.nio.file.Files.exists(rollbackManifest));

            trace.beforePrepare((connection, command) -> {});
            trace.afterCommit(connection -> {
                throw new java.sql.SQLException("injected lost commit receipt", "08006");
            });
            java.nio.file.Path unknownManifest = migration.getRoot().toPath().resolve("sparse-unknown.json");
            OpenGaussMilvusException unknown = assertThrows(OpenGaussMilvusException.class,
                    () -> client.upgradeSparseField(name, "embedding", unknownManifest, false));
            assertEquals("unknown", unknown.getCommitOutcome());
            org.junit.Assert.assertTrue(java.nio.file.Files.isRegularFile(unknownManifest));
            org.junit.Assert.assertTrue(
                    unknown.getMessage().contains(unknownManifest.toAbsolutePath().toString()));
            org.junit.Assert.assertFalse(java.nio.file.Files.exists(
                    unknownManifest.resolveSibling(unknownManifest.getFileName().toString() + ".pending")));
        }
    }

    @Test
    public void sparseIpIncludesPositiveZeroAndNegativeCandidates() throws Exception {
        String name = "sparse_signed_scores";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            client.createCollection(request(name));
            client.insert(InsertReq.builder().collectionName(name).data(Arrays.asList(
                    row(1, "positive", "{\"7\":2}"), row(2, "zero", "{\"8\":1}"),
                    row(3, "negative", "{\"7\":-2}"))).build());
            java.util.SortedMap<Long, Float> coordinates = new java.util.TreeMap<>();
            coordinates.put(7L, 1F);
            io.milvus.v2.service.vector.request.data.SparseFloatVec query =
                    new io.milvus.v2.service.vector.request.data.SparseFloatVec(coordinates);
            io.milvus.v2.service.vector.request.SearchReq request =
                    io.milvus.v2.service.vector.request.SearchReq.builder()
                            .collectionName(name).limit(3)
                            .data(Collections.singletonList(query)).build();
            List<SearchResult> hits =
                    client.search(request).getSearchResults().get(0);
            assertEquals(3, hits.size());
            assertEquals(2F, hits.get(0).getScore(), 0F);
            assertEquals(0F, hits.get(1).getScore(), 0F);
            assertEquals(-2F, hits.get(2).getScore(), 0F);
            request.setSearchParams(new java.util.HashMap<>());
            request.getSearchParams().put("radius", -2);
            request.getSearchParams().put("range_filter", 0);
            hits = client.search(request).getSearchResults().get(0);
            assertEquals(1, hits.size());
            assertEquals(2L, hits.get(0).getId());

            request.setSearchParams(Collections.emptyMap());
            java.util.SortedMap<Long, Float> zero = new java.util.TreeMap<>();
            zero.put(7L, -0F);
            request.setData(Arrays.asList(
                    new io.milvus.v2.service.vector.request.data.SparseFloatVec(new java.util.TreeMap<>()),
                    new io.milvus.v2.service.vector.request.data.SparseFloatVec(zero)));
            List<List<SearchResult>> zeroGroups = client.search(request).getSearchResults();
            assertEquals(2, zeroGroups.size());
            // Equal inner products use descending internal row IDs.
            for (List<SearchResult> group : zeroGroups) {
                assertEquals(3, group.size());
                assertEquals(3L, group.get(0).getId());
                assertEquals(2L, group.get(1).getId());
                assertEquals(1L, group.get(2).getId());
                for (SearchResult hit : group) {
                    assertEquals(0F, hit.getScore(), 0F);
                }
            }
        }
    }

    @Test
    public void secondSqlFailureRestoresLogicalMapAndSearchColumn() throws Exception {
        String name = "sparse_rollback";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            client.createCollection(request(name));
            client.insert(
                    InsertReq.builder()
                            .collectionName(name)
                            .data(Collections.singletonList(row(1, "old", "{\"0\":1,\"2\":0}")))
                            .build());
            sql.execute(
                    "ALTER TABLE \""
                            + InsertIT.physical(name)
                            + "\" ADD CONSTRAINT reject_sparse CHECK(f100 <> 9)");
            OpenGaussMilvusException failure =
                    assertThrows(
                            OpenGaussMilvusException.class,
                            () ->
                                    client.upsert(
                                            UpsertReq.builder()
                                                    .collectionName(name)
                                                    .data(
                                                            Arrays.asList(
                                                                    row(1, "new", "{\"1\":2}"),
                                                                    row(9, "reject", "{\"1\":3}")))
                                                    .build()));
            assertEquals("23514", failure.getSqlState());
            assertEquals("rolled_back", failure.getCommitOutcome());
            assertEquals(
                    1L,
                    client.getCollectionStats(
                                    GetCollectionStatsReq.builder().collectionName(name).build())
                            .getNumOfEntities()
                            .longValue());
            verifyReopened(name);
            try (java.sql.ResultSet stored =
                    sql.executeQuery(
                            "SELECT f101_sparse::text FROM \"" + InsertIT.physical(name) + "\"")) {
                org.junit.Assert.assertTrue(stored.next());
                assertEquals("{1:1}/1000000000", stored.getString(1));
                org.junit.Assert.assertFalse(stored.next());
            }
        }
    }

    @Test
    public void nullableSparseAndBinaryKeepNullDistinctFromEmptyVectors() throws Exception {
        for (DataType type : Arrays.asList(DataType.SparseFloatVector, DataType.BinaryVector)) {
            String name = "nullable_" + type.name();
            CreateCollectionReq request = request(name);
            CreateCollectionReq.FieldSchema field = request.getCollectionSchema().getField("embedding");
            field.setIsNullable(true);
            if (type == DataType.BinaryVector) {
                field.setDimension(16);
                field.setDataType(type);
                request.setIndexParams(Collections.singletonList(IndexParam.builder().fieldName("embedding")
                        .indexType(IndexParam.IndexType.BIN_FLAT).metricType(IndexParam.MetricType.HAMMING).build()));
            }
            try (OpenGaussMilvusClient client = IntegrationSupport.client();
                    Connection observer = IntegrationSupport.observer();
                    Statement sql = observer.createStatement()) {
                client.createCollection(request);
                client.insert(InsertReq.builder().collectionName(name)
                        .data(Arrays.asList(row(1, "null", "null"),
                                row(2, "empty", type == DataType.BinaryVector ? "[0,0]" : "{}"))).build());
                String columns = type == DataType.BinaryVector ? "f101 IS NULL"
                        : "f101 IS NULL AND f101_sparse IS NULL";
                try (java.sql.ResultSet result = sql.executeQuery("SELECT " + columns + " FROM "
                        + InsertIT.physical(name) + " ORDER BY f100")) {
                    org.junit.Assert.assertTrue(result.next() && result.getBoolean(1));
                    org.junit.Assert.assertTrue(result.next() && !result.getBoolean(1));
                }
                java.util.Map<String, Object> entity = client.get(GetReq.builder().collectionName(name)
                        .ids(Collections.singletonList(1L)).outputFields(Collections.singletonList("embedding"))
                        .build()).getQueryResults().get(0).getEntity();
                org.junit.Assert.assertNull(entity.get("embedding"));
            }
        }
    }

    private void verifyReopened(String name) {
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            java.util.Map<String, Object> entity =
                    client.get(
                                    GetReq.builder()
                                            .collectionName(name)
                                            .ids(Collections.singletonList(1L))
                                            .outputFields(Arrays.asList("title", "embedding"))
                                            .build())
                            .getQueryResults()
                            .get(0)
                            .getEntity();
            assertEquals("old", entity.get("title"));
            java.util.SortedMap<?, ?> vector =
                    java.util.SortedMap.class.cast(entity.get("embedding"));
            assertEquals(Float.valueOf(1F), vector.get(0L));
            assertEquals(Float.valueOf(0F), vector.get(2L));
            assertEquals(2, vector.size());
        }
    }

    private CreateCollectionReq request(String name) {
        CreateCollectionReq request = SchemaTest.request(name, DataType.Int64, false);
        request.getCollectionSchema()
                .getFieldSchemaList()
                .get(1)
                .setDataType(DataType.SparseFloatVector);
        request.getCollectionSchema().getFieldSchemaList().get(1).setDimension(null);
        request.setIndexParams(
                Collections.singletonList(
                        IndexParam.builder()
                                .fieldName("embedding")
                                .indexType(IndexParam.IndexType.SPARSE_INVERTED_INDEX)
                                .metricType(IndexParam.MetricType.IP)
                                .build()));
        return request;
    }

    private JsonObject row(long id, String title, String bytes) {
        JsonObject row = InsertIT.row(id, title);
        row.add("embedding", JsonParser.parseString(bytes));
        return row;
    }
}
