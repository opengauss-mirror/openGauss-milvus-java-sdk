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
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.collection.request.GetLoadStateReq;
import io.milvus.v2.service.collection.request.HasCollectionReq;
import io.milvus.v2.service.database.request.CreateDatabaseReq;
import io.milvus.v2.service.database.request.DropDatabaseReq;
import io.milvus.v2.service.index.request.ListIndexesReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.TestConnections;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.Arrays;
import java.util.Collections;
import java.util.UUID;
import java.util.concurrent.Callable;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Observes real blocked writes and multi-transaction DDL to verify non-draining useDatabase,
 * saturated-pool interruption, close() draining, and frozen OperationContext isolation.
 *
 * @since 0.1.0
 */
public class DatabaseConcurrencyIT {
    private static final String COLLECTION = "routing_items";

    @Test
    public void switchPublishesWithoutDrainingPoolAndInFlightWriteKeepsNamespace() throws Exception {
        exercise("switch", 16);
    }

    @Test
    public void interruptedSwitchOnSaturatedPoolKeepsThePreviousRouteUsable() throws Exception {
        exercise("interrupt", 1);
    }

    @Test
    public void closeWaitsForWriteAndRejectsSubsequentRequests() throws Exception {
        exercise("close", 16);
    }

    @Test
    public void createCollectionIndexSticksToEntryDatabaseAcrossSwitch() throws Exception {
        String first = "create_ctx_a_" + UUID.randomUUID().toString().replace("-", "").substring(0, 12);
        String second = "create_ctx_b_" + UUID.randomUUID().toString().replace("-", "").substring(0, 12);
        String colName = "ctx_index_col";
        SearchSqlTrace trace = new SearchSqlTrace();
        ExecutorService workers = TestConnections.fixedPool(2);
        try (OpenGaussMilvusClient client = TestConnections.client(trace);
                Connection blocker = IntegrationSupport.observer()) {
            client.createDatabase(CreateDatabaseReq.builder().databaseName(first).build());
            client.createDatabase(CreateDatabaseReq.builder().databaseName(second).build());
            client.useDatabase(first);
            String firstSchema = DatabaseIT.physical(blocker, first);
            CreateContextCase scenario = new CreateContextCase(first, second, firstSchema, colName);
            try {
                runCreateIndexAcrossUseDatabase(client, trace, blocker, workers, scenario);
            } finally {
                blocker.rollback();
                workers.shutdownNow();
                assertTrue(workers.awaitTermination(5, TimeUnit.SECONDS));
                cleanupCreateContextTest(first, second, colName);
            }
        }
    }

    private void runCreateIndexAcrossUseDatabase(
            OpenGaussMilvusClient client, SearchSqlTrace trace, Connection blocker,
            ExecutorService workers, CreateContextCase scenario) throws Exception {
        CountDownLatch baseTxCommitted = new CountDownLatch(1);
        CountDownLatch lockAcquired = new CountDownLatch(1);
        AtomicBoolean isCreating = pauseAfterFirstCommit(trace, baseTxCommitted, lockAcquired);
        Future<?> createTask = workers.submit(() -> client.createCollection(indexedCreateReq(scenario.colName)));
        assertTrue("createCollection Tx1 did not commit", baseTxCommitted.await(10, TimeUnit.SECONDS));
        isCreating.set(false);
        String physicalTable = table(blocker, scenario.firstSchema, scenario.colName);
        blocker.setAutoCommit(false);
        try (Statement lockSql = blocker.createStatement()) {
            lockSql.execute("LOCK TABLE \"" + scenario.firstSchema + "\".\"" + physicalTable
                    + "\" IN ACCESS EXCLUSIVE MODE");
        }
        lockAcquired.countDown();
        awaitRelationLockWait(scenario.firstSchema, physicalTable, false);
        assertFalse("createCollection must be stalled in index-creation stage", createTask.isDone());
        client.useDatabase(scenario.second);
        assertEquals(scenario.second, client.currentUsedDatabase());
        blocker.rollback();
        createTask.get(15, TimeUnit.SECONDS);
        assertCreatedOnlyInFirstDatabase(client, scenario.first, scenario.second, scenario.colName);
    }

    private static AtomicBoolean pauseAfterFirstCommit(
            SearchSqlTrace trace, CountDownLatch baseTxCommitted, CountDownLatch lockAcquired) {
        AtomicInteger commitsInCreate = new AtomicInteger();
        AtomicBoolean creating = new AtomicBoolean(true);
        trace.afterCommit(connection -> {
            if (creating.get() && commitsInCreate.incrementAndGet() == 1) {
                baseTxCommitted.countDown();
                try {
                    if (!lockAcquired.await(10, TimeUnit.SECONDS)) {
                        throw new java.sql.SQLException("Timed out waiting for external table lock");
                    }
                } catch (InterruptedException interrupted) {
                    Thread.currentThread().interrupt();
                    throw new java.sql.SQLException("Interrupted", interrupted);
                }
            }
        });
        return creating;
    }

    private static CreateCollectionReq indexedCreateReq(String colName) {
        CreateCollectionReq createReq = SchemaTest.request(colName, DataType.Int64, false);
        createReq.setIndexParams(Collections.singletonList(SchemaDsl.hnswIndex(
                "embedding", "idx_emb", IndexParam.MetricType.L2, Collections.singletonMap("M", 8))));
        return createReq;
    }

    private static void assertCreatedOnlyInFirstDatabase(
            OpenGaussMilvusClient client, String first, String second, String colName) {
        assertTrue(client.hasCollection(HasCollectionReq.builder()
                .databaseName(first).collectionName(colName).build()));
        assertFalse(client.hasCollection(HasCollectionReq.builder()
                .databaseName(second).collectionName(colName).build()));
        assertEquals(Collections.singletonList("idx_emb"), client.listIndexes(
                ListIndexesReq.builder().databaseName(first).collectionName(colName).build()));
        assertTrue(client.getLoadState(GetLoadStateReq.builder()
                .databaseName(first).collectionName(colName).build()));
    }

    private static void cleanupCreateContextTest(String first, String second, String colName) {
        try (OpenGaussMilvusClient cleaner = IntegrationSupport.client()) {
            if (cleaner.hasCollection(HasCollectionReq.builder()
                    .databaseName(first).collectionName(colName).build())) {
                cleaner.dropCollection(DropCollectionReq.builder()
                        .databaseName(first).collectionName(colName).build());
            }
            cleaner.dropDatabase(DropDatabaseReq.builder().databaseName(first).build());
            cleaner.dropDatabase(DropDatabaseReq.builder().databaseName(second).build());
        }
    }

    private void exercise(String action, int maxConnections) throws Exception {
        String first = "route_a_" + UUID.randomUUID().toString().replace("-", "");
        String second = "route_b_" + UUID.randomUUID().toString().replace("-", "");
        ExecutorService workers = TestConnections.fixedPool(2);
        try (OpenGaussMilvusClient client = IntegrationSupport.client(maxConnections, 32);
                Connection observer = IntegrationSupport.observer()) {
            prepare(client, first);
            prepare(client, second);
            client.useDatabase(first);
            try {
                String schema = DatabaseIT.physical(observer, first);
                Future<?> write = lockAndStartWrite(client, observer, schema, workers);
                awaitAction(
                        client,
                        second,
                        action,
                        workers,
                        () -> {
                            observer.commit();
                            return write.get(10, TimeUnit.SECONDS);
                        });
                assertActionResult(client, first, second, action);
                verifyWrittenNamespace(first, second);
            } finally {
                observer.rollback();
                workers.shutdownNow();
                assertTrue(workers.awaitTermination(5, TimeUnit.SECONDS));
                cleanup(first, second);
            }
        }
    }

    private Future<?> lockAndStartWrite(
            OpenGaussMilvusClient client, Connection observer, String schema, ExecutorService workers)
            throws Exception {
        String table = table(observer, schema, COLLECTION);
        observer.setAutoCommit(false);
        try (Statement sql = observer.createStatement()) {
            sql.execute("LOCK TABLE \"" + schema + "\".\"" + table + "\" IN ACCESS EXCLUSIVE MODE");
        }
        Future<?> write = workers.submit(() -> client.insert(InsertReq.builder()
                .collectionName(COLLECTION)
                .data(Collections.singletonList(InsertIT.row(2, "inflight")))
                .build()));
        awaitRelationLockWait(schema, table, true);
        return write;
    }

    private void awaitAction(
            OpenGaussMilvusClient client, String second, String action,
            ExecutorService workers, Callable<?> releaseAndAwaitWrite) throws Exception {
        if ("switch".equals(action)) {
            // Non-draining useDatabase with maxConnections > 1 completes immediately while write is blocked!
            client.useDatabase(second);
            assertEquals(second, client.currentUsedDatabase());
            releaseAndAwaitWrite.call();
            return;
        }
        AtomicBoolean isInterrupted = new AtomicBoolean();
        AtomicReference<Thread> thread = new AtomicReference<>();
        CountDownLatch entered = new CountDownLatch(1);
        CountDownLatch completed = new CountDownLatch(1);
        Future<?> operation =
                workers.submit(
                        () -> {
                            thread.set(Thread.currentThread());
                            entered.countDown();
                            try {
                                if ("close".equals(action)) {
                                    client.close();
                                } else {
                                    client.useDatabase(second);
                                }
                            } catch (InterruptedException failure) {
                                isInterrupted.set(true);
                                Thread.currentThread().interrupt();
                            } finally {
                                completed.countDown();
                            }
                        });
        assertTrue(entered.await(5, TimeUnit.SECONDS));
        IntegrationSupport.awaitClientWait(thread, "close".equals(action) ? "close" : "useDatabase");
        assertFalse(operation.isDone());
        if ("interrupt".equals(action)) {
            assertTrue(operation.cancel(true));
            assertTrue(completed.await(5, TimeUnit.SECONDS));
            assertTrue(isInterrupted.get());
        }
        releaseAndAwaitWrite.call();
        if (!"interrupt".equals(action)) {
            operation.get(10, TimeUnit.SECONDS);
        }
    }

    private void assertActionResult(
            OpenGaussMilvusClient client, String first, String second, String action) {
        if ("close".equals(action)) {
            assertTrue(client.isClosed());
            assertThrows(OpenGaussMilvusException.class, () -> client.listCollections());
        } else if ("switch".equals(action)) {
            assertEquals(second, client.currentUsedDatabase());
        } else {
            assertFalse(client.isClosed());
            assertEquals(first, client.currentUsedDatabase());
            assertEquals(1, client.query(QueryReq.builder()
                    .collectionName(COLLECTION).ids(Collections.singletonList(2L)).build())
                    .getQueryResults().size());
        }
    }

    private void awaitRelationLockWait(String schema, String table, boolean isSdkRowWrite) throws Exception {
        String query = isSdkRowWrite
                ? "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_locks l"
                        + " JOIN pg_catalog.pg_stat_activity a ON a.pid=l.pid AND a.datid=l.database"
                        + " JOIN pg_catalog.pg_class c ON c.oid=l.relation"
                        + " JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace"
                        + " WHERE l.locktype='relation' AND NOT l.granted AND l.mode='RowExclusiveLock'"
                        + " AND a.datname=current_database() AND a.usename=current_user"
                        + " AND a.application_name='opengauss_milvus_sdk' AND n.nspname=? AND c.relname=?)"
                : "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_locks l"
                        + " JOIN pg_catalog.pg_class c ON c.oid=l.relation"
                        + " JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace"
                        + " WHERE l.locktype='relation' AND NOT l.granted AND n.nspname=? AND c.relname=?)";
        int maxAttempts = isSdkRowWrite ? 200 : 300;
        try (Connection observer = IntegrationSupport.observer();
                PreparedStatement sql = observer.prepareStatement(query)) {
            sql.setString(1, schema);
            sql.setString(2, table);
            for (int attempt = 0; attempt < maxAttempts; attempt++) {
                try (ResultSet result = sql.executeQuery()) {
                    result.next();
                    if (result.getBoolean(1)) {
                        return;
                    }
                }
                Thread.sleep(10);
            }
        }
        org.junit.Assert.fail(isSdkRowWrite
                ? "The SDK write never waited on its collection's relation lock"
                : "createCollection index stage never waited on the external table lock");
    }

    private void prepare(OpenGaussMilvusClient client, String database) {
        client.createDatabase(CreateDatabaseReq.builder().databaseName(database).build());
        CreateCollectionReq request = SchemaTest.request(COLLECTION, DataType.Int64, false);
        request.setDatabaseName(database);
        request.setIndexParams(Collections.singletonList(SchemaDsl.flatIndex("embedding", IndexParam.MetricType.L2)));
        client.createCollection(request);
    }

    private String table(Connection observer, String schema, String collectionName) throws Exception {
        try (PreparedStatement sql =
                observer.prepareStatement(
                        "SELECT definition FROM \""
                                + schema
                                + "\"._og_milvus_java_collections WHERE collection_name=?")) {
            sql.setString(1, collectionName);
            try (ResultSet rows = sql.executeQuery()) {
                assertTrue(rows.next());
                return CollectionDefinition.fromJson(rows.getString(1)).getTableName();
            }
        }
    }

    private void verifyWrittenNamespace(String first, String second) {
        try (OpenGaussMilvusClient reader = IntegrationSupport.client()) {
            assertEquals(
                    1,
                    reader.query(
                                    QueryReq.builder()
                                            .databaseName(first)
                                            .collectionName(COLLECTION)
                                            .ids(Collections.singletonList(2L))
                                            .build())
                            .getQueryResults()
                            .size());
            assertTrue(
                    reader.query(
                                    QueryReq.builder()
                                            .databaseName(second)
                                            .collectionName(COLLECTION)
                                            .ids(Collections.singletonList(2L))
                                            .build())
                            .getQueryResults()
                            .isEmpty());
        }
    }

    private void cleanup(String first, String second) {
        try (OpenGaussMilvusClient cleaner = IntegrationSupport.client()) {
            for (String database : Arrays.asList(first, second)) {
                cleaner.dropCollection(
                        DropCollectionReq.builder()
                                .databaseName(database)
                                .collectionName(COLLECTION)
                                .build());
                cleaner.dropDatabase(DropDatabaseReq.builder().databaseName(database).build());
            }
        }
    }

    private static final class CreateContextCase {
        private final String first;
        private final String second;
        private final String firstSchema;
        private final String colName;

        private CreateContextCase(String first, String second, String firstSchema, String colName) {
            this.first = first;
            this.second = second;
            this.firstSchema = firstSchema;
            this.colName = colName;
        }
    }
}
