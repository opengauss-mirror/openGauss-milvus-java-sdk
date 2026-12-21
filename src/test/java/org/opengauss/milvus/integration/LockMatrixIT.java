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

import io.milvus.v2.exception.ErrorCode;
import io.milvus.v2.service.collection.request.DescribeCollectionReq;
import io.milvus.v2.service.collection.request.HasCollectionReq;
import io.milvus.v2.service.collection.request.TruncateCollectionReq;
import io.milvus.v2.service.database.request.CreateDatabaseReq;
import io.milvus.v2.service.database.request.DropDatabaseReq;
import io.milvus.v2.service.vector.request.data.EmbeddedText;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.SearchResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.TestConnections;

import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Verifies the unified lock matrix on real openGauss connections: zero BM25 insert 40P01
 * deadlocks, read-path ACCESS SHARE cap, truncate ACCESS EXCLUSIVE, and pure-SELECT cold reads.
 *
 * @since 0.1.0
 */
public class LockMatrixIT {
    @Test
    public void concurrentBm25InsertsNeverTriggerDeadlock() throws Exception {
        try (OpenGaussMilvusClient writerA = IntegrationSupport.client();
                OpenGaussMilvusClient writerB = IntegrationSupport.client()) {
            IntegrationSupport.verifyConcurrentBm25Inserts("lock_bm25_concurrent", 20, writerA, writerB);
        }
    }

    @Test
    public void searchAndHybridSearchHoldZeroAdvisoryLocksAndAtMostAccessShare() throws Exception {
        String name = "lock_read_cap";
        SearchSqlTrace trace = new SearchSqlTrace();
        List<String> executedSql = Collections.synchronizedList(new ArrayList<>());
        AtomicReference<Set<String>> relationLocks = new AtomicReference<>(Collections.emptySet());
        AtomicReference<Integer> advisoryLocks = new AtomicReference<>(-1);
        try (OpenGaussMilvusClient setup = IntegrationSupport.client();
                OpenGaussMilvusClient reader = TestConnections.client(trace)) {
            HybridFixtures.prepare(setup, name);
            trace.beforePrepare((connection, sql) -> executedSql.add(sql));
            trace.beforeCommit(connection -> {
                relationLocks.set(IntegrationSupport.currentRelationLockModes(connection));
                advisoryLocks.set(currentAdvisoryLockCount(connection));
            });
            verifyReadSearchLockCap(reader, name, advisoryLocks, relationLocks);
            assertReadSqlHasNoWriteLocks(executedSql);
        }
    }

    private static void verifyReadSearchLockCap(
            OpenGaussMilvusClient reader, String name,
            AtomicReference<Integer> advisoryLocks, AtomicReference<Set<String>> relationLocks) {
        SearchResp dense = reader.search(SchemaDsl.singleVectorSearch(
                name, "dense_a", new FloatVec(Arrays.asList(1F, 0F)), 2));
        assertFalse(dense.getSearchResults().get(0).isEmpty());
        assertEquals(Integer.valueOf(0), advisoryLocks.get());
        assertOnlyAccessShare(relationLocks.get());
        SearchResp bm25 = reader.search(SchemaDsl.singleVectorSearch(
                name, "sparse", new EmbeddedText("database"), 2));
        assertFalse(bm25.getSearchResults().get(0).isEmpty());
        assertEquals(Integer.valueOf(0), advisoryLocks.get());
        assertOnlyAccessShare(relationLocks.get());
        SearchResp hybrid = reader.hybridSearch(
                SchemaDsl.denseTextRrfHybrid(name, "dense_a", "sparse", "database", 2));
        assertFalse(hybrid.getSearchResults().get(0).isEmpty());
        assertEquals(Integer.valueOf(0), advisoryLocks.get());
        assertOnlyAccessShare(relationLocks.get());
    }

    private static void assertReadSqlHasNoWriteLocks(List<String> executedSql) {
        for (String sql : executedSql) {
            String upper = sql.toUpperCase(Locale.ROOT);
            assertFalse("Read SQL must not take advisory locks: " + sql,
                    upper.contains("PG_ADVISORY_XACT_LOCK"));
            assertFalse("Read SQL must not take SHARE UPDATE EXCLUSIVE: " + sql,
                    upper.contains("SHARE UPDATE EXCLUSIVE"));
            assertFalse("Read SQL must not take SHARE ROW EXCLUSIVE: " + sql,
                    upper.contains("SHARE ROW EXCLUSIVE"));
            assertFalse("Read SQL must not take FOR SHARE/UPDATE: " + sql,
                    upper.contains("FOR SHARE") || upper.contains("FOR UPDATE"));
            assertFalse("Read SQL must not execute CREATE TABLE: " + sql,
                    upper.contains("CREATE TABLE"));
        }
    }

    @Test
    public void truncateCollectionAcquiresAccessExclusiveOnPhysicalTable() throws Exception {
        String name = "lock_truncate_ae";
        SearchSqlTrace trace = new SearchSqlTrace();
        AtomicReference<Set<String>> physicalLocks = new AtomicReference<>(Collections.emptySet());
        AtomicReference<Set<String>> catalogLocks = new AtomicReference<>(Collections.emptySet());
        try (OpenGaussMilvusClient client = TestConnections.client(trace)) {
            HybridFixtures.prepare(client, name);
            String physical = InsertIT.physical(name);
            trace.beforeCommit(connection -> {
                physicalLocks.set(relationLockModesForTable(connection, physical));
                catalogLocks.set(relationLockModesForTable(connection, "_og_milvus_java_collections"));
            });
            client.truncateCollection(TruncateCollectionReq.builder().collectionName(name).build());
            assertTrue("truncateCollection must hold AccessExclusiveLock on physical table: " + physicalLocks.get(),
                    physicalLocks.get().contains("AccessExclusiveLock"));
            assertFalse("truncateCollection must not hold ShareRowExclusiveLock on catalog table: "
                    + catalogLocks.get(),
                    catalogLocks.get().contains("ShareRowExclusiveLock"));
        }
    }

    @Test
    public void coldReadsOnEmptyNonDefaultDatabaseDoNotCreateCatalogTables() throws Exception {
        String database = "lock_cold_" + UUID.randomUUID().toString().replace("-", "").substring(0, 12);
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer()) {
            client.createDatabase(CreateDatabaseReq.builder().databaseName(database).build());
            try {
                client.useDatabase(database);
                assertTrue(client.listCollections().getCollectionNames().isEmpty());
                assertFalse(client.hasCollection(HasCollectionReq.builder().collectionName("missing").build()));
                OpenGaussMilvusException missing = assertThrows(
                        OpenGaussMilvusException.class,
                        () -> client.describeCollection(
                                DescribeCollectionReq.builder().collectionName("missing").build()));
                assertEquals(ErrorCode.INVALID_PARAMS, missing.getErrorCode());
                assertEquals("Collection catalog is not initialized", missing.getMessage());

                String schema = DatabaseIT.physical(observer, database);
                assertFalse("Cold reads must not create collection catalog table",
                        relationExists(observer, schema, "_og_milvus_java_collections"));
                assertFalse("Cold reads must not create alias catalog table",
                        relationExists(observer, schema, "_og_milvus_java_aliases"));
            } finally {
                client.useDatabase("default");
                client.dropDatabase(DropDatabaseReq.builder().databaseName(database).build());
            }
        }
    }

    private static void assertOnlyAccessShare(Set<String> modes) {
        for (String mode : modes) {
            assertEquals("Pure read must only acquire AccessShareLock, observed: " + modes,
                    "AccessShareLock", mode);
        }
    }

    private static Set<String> relationLockModesForTable(Connection connection, String table)
            throws SQLException {
        Set<String> modes = new HashSet<>();
        try (PreparedStatement sql = connection.prepareStatement(
                "SELECT DISTINCT l.mode FROM pg_catalog.pg_locks l"
                        + " JOIN pg_catalog.pg_class c ON c.oid=l.relation"
                        + " WHERE l.pid=pg_backend_pid() AND l.locktype='relation' AND c.relname=?")) {
            sql.setString(1, table);
            try (ResultSet rows = sql.executeQuery()) {
                while (rows.next()) {
                    modes.add(rows.getString(1));
                }
            }
        }
        return modes;
    }

    private static int currentAdvisoryLockCount(Connection connection) throws SQLException {
        try (PreparedStatement sql = connection.prepareStatement(
                "SELECT count(*) FROM pg_catalog.pg_locks"
                        + " WHERE pid=pg_backend_pid() AND locktype='advisory'")) {
            try (ResultSet rows = sql.executeQuery()) {
                rows.next();
                return rows.getInt(1);
            }
        }
    }

    private static boolean relationExists(Connection connection, String schema, String name)
            throws SQLException {
        try (PreparedStatement sql = connection.prepareStatement(
                "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_class c"
                        + " JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace"
                        + " WHERE n.nspname=? AND c.relname=?)")) {
            sql.setString(1, schema);
            sql.setString(2, name);
            try (ResultSet rows = sql.executeQuery()) {
                rows.next();
                return rows.getBoolean(1);
            }
        }
    }
}
