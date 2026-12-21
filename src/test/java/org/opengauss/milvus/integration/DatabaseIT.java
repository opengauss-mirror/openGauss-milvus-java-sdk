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
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.database.request.CreateDatabaseReq;
import io.milvus.v2.service.database.request.DropDatabaseReq;
import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.Arrays;
import java.util.Collections;
import java.util.UUID;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Future;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;

/**
 * Verifies actual database-directory rollback, ownership protection and concurrent creation.
 *
 * @since 0.1.0
 */
public class DatabaseIT {
    @Test
    public void analyzeUpdatesUnloadedCollectionStatsOnlyInTheSelectedDatabase() throws Exception {
        String database = "analyze_scope";
        String collection = "analyze_rows";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer()) {
            client.createDatabase(CreateDatabaseReq.builder().databaseName(database).build());
            try {
                client.useDatabase(database);
                client.createCollection(SchemaTest.request(collection, DataType.Int64, false));
                client.insert(
                        InsertReq.builder()
                                .collectionName(collection)
                                .data(Arrays.asList(InsertIT.row(1L, "one"), InsertIT.row(2L, "two")))
                                .build());
                client.createIndex(
                        CreateIndexReq.builder()
                                .collectionName(collection)
                                .indexParams(Collections.singletonList(
                                        MultiVectorIT.denseIndex("embedding")))
                                .build());
                String schema = physical(observer, database);
                String table = collectionTable(observer, schema, collection);
                assertFalse(hasPlannerStats(observer, schema, table));
                client.useDatabase("default");
                assertThrows(
                        OpenGaussMilvusException.class, () -> client.analyzeCollection(collection));
                assertFalse(hasPlannerStats(observer, schema, table));
                client.useDatabase(database);
                client.analyzeCollection(collection);
                assertTrue(hasPlannerStats(observer, schema, table));
                client.loadCollection(LoadCollectionReq.builder().collectionName(collection).build());
                assertEquals(
                        2,
                        client.query(QueryReq.builder().collectionName(collection).limit(2).build())
                                .getQueryResults().size());
            } finally {
                client.useDatabase(database);
                client.dropCollection(DropCollectionReq.builder().collectionName(collection).build());
                client.useDatabase("default");
                client.dropDatabase(DropDatabaseReq.builder().databaseName(database).build());
            }
        }
    }

    private static String collectionTable(Connection observer, String schema, String collection)
            throws Exception {
        try (PreparedStatement query = observer.prepareStatement(
                "SELECT COALESCE(definition::jsonb->'sql'->>'tableName', definition::jsonb->>'tableName') FROM \""
                        + schema + "\"._og_milvus_java_collections"
                        + " WHERE collection_name=?")) {
            query.setString(1, collection);
            try (ResultSet row = query.executeQuery()) {
                assertTrue(row.next());
                return row.getString(1);
            }
        }
    }

    private static boolean hasPlannerStats(Connection connection, String schema, String table)
            throws Exception {
        try (PreparedStatement query = connection.prepareStatement(
                        "SELECT 1 FROM pg_catalog.pg_stats WHERE schemaname=? AND tablename=?"
                                + " AND attname='f100'")) {
            query.setString(1, schema);
            query.setString(2, table);
            try (ResultSet rows = query.executeQuery()) {
                return rows.next();
            }
        }
    }

    @Test
    public void rejectedDirectoryInsertRollsBackCreatedSchema() throws Exception {
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            ensureDatabaseRegistry(client);
            long before = schemas(sql);
            sql.execute(
                    "ALTER TABLE _og_milvus_java_databases ADD CONSTRAINT reject_database"
                        + " CHECK(database_name <> 'rejected_db')");
            try {
                OpenGaussMilvusException failure =
                        assertThrows(
                                OpenGaussMilvusException.class,
                                () ->
                                        client.createDatabase(
                                                CreateDatabaseReq.builder()
                                                        .databaseName("rejected_db")
                                                        .build()));
                assertEquals("23514", failure.getSqlState());
                assertEquals("rolled_back", failure.getCommitOutcome());
                assertEquals(before, schemas(sql));
                assertFalse(client.listDatabases().getDatabaseNames().contains("rejected_db"));
                assertEquals("default", client.currentUsedDatabase());
            } finally {
                sql.execute(
                        "ALTER TABLE _og_milvus_java_databases DROP CONSTRAINT reject_database");
            }
        }
    }

    @Test
    public void externalTableProtectsEmptyNamespaceWithoutCascade() throws Exception {
        String database = "external_objects";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            client.createDatabase(CreateDatabaseReq.builder().databaseName(database).build());
            String schema = physical(observer, database);
            sql.execute("CREATE TABLE \"" + schema + "\".external_data (value INTEGER)");
            try {
                assertThrows(
                        OpenGaussMilvusException.class,
                        () ->
                                client.dropDatabase(
                                        DropDatabaseReq.builder().databaseName(database).build()));
                try (ResultSet result =
                        sql.executeQuery("SELECT count(*) FROM \"" + schema + "\".external_data")) {
                    assertTrue(result.next());
                    assertEquals(0, result.getInt(1));
                }
                assertTrue(client.listDatabases().getDatabaseNames().contains(database));
            } finally {
                sql.execute("DROP TABLE \"" + schema + "\".external_data");
                client.dropDatabase(DropDatabaseReq.builder().databaseName(database).build());
            }
        }
    }

    @Test
    public void unmarkedSchemaIsNeverAdoptedAfterForgedDirectoryRow() throws Exception {
        String schema = "_og_mj_db_" + UUID.randomUUID().toString().replace("-", "");
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            ensureDatabaseRegistry(client);
            sql.execute("CREATE SCHEMA \"" + schema + "\"");
            try {
                try (PreparedStatement insert =
                        observer.prepareStatement(
                                "INSERT INTO _og_milvus_java_databases VALUES (?,?)")) {
                    insert.setString(1, "unmarked_db");
                    insert.setString(2, schema);
                    insert.executeUpdate();
                }
                assertThrows(
                        OpenGaussMilvusException.class, () -> client.useDatabase("unmarked_db"));
                assertEquals("default", client.currentUsedDatabase());
                assertThrows(
                        OpenGaussMilvusException.class,
                        () ->
                                client.dropDatabase(
                                        DropDatabaseReq.builder()
                                                .databaseName("unmarked_db")
                                                .build()));
            } finally {
                sql.execute(
                        "DELETE FROM _og_milvus_java_databases WHERE database_name='unmarked_db'");
                sql.execute("DROP SCHEMA \"" + schema + "\"");
            }
        }
    }

    @Test
    public void concurrentDatabaseCreationPublishesOneSchema() throws Exception {
        String database = "concurrent_database";
        ThreadPoolExecutor workers =
                new ThreadPoolExecutor(
                        2,
                        2,
                        0L,
                        TimeUnit.MILLISECONDS,
                        new ArrayBlockingQueue<Runnable>(2),
                        new ThreadPoolExecutor.AbortPolicy());
        CountDownLatch start = new CountDownLatch(1);
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            Future<Boolean> first = workers.submit(() -> createOnce(database, start));
            Future<Boolean> second = workers.submit(() -> createOnce(database, start));
            start.countDown();
            assertTrue(first.get(15, TimeUnit.SECONDS) ^ second.get(15, TimeUnit.SECONDS));
            assertTrue(client.listDatabases().getDatabaseNames().contains(database));
            client.dropDatabase(DropDatabaseReq.builder().databaseName(database).build());
        } finally {
            workers.shutdownNow();
            assertTrue(workers.awaitTermination(5, TimeUnit.SECONDS));
        }
    }

    private boolean createOnce(String name, CountDownLatch start) throws Exception {
        start.await();
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            try {
                client.createDatabase(CreateDatabaseReq.builder().databaseName(name).build());
                return true;
            } catch (OpenGaussMilvusException failure) {
                assertEquals(
                        io.milvus.v2.exception.ErrorCode.INVALID_PARAMS, failure.getErrorCode());
                return false;
            }
        }
    }

    static String physical(Connection connection, String name) throws Exception {
        try (PreparedStatement statement =
                connection.prepareStatement(
                        "SELECT schema_name FROM _og_milvus_java_databases WHERE"
                            + " database_name=?")) {
            statement.setString(1, name);
            try (ResultSet result = statement.executeQuery()) {
                assertTrue(result.next());
                return result.getString(1);
            }
        }
    }

    private static void ensureDatabaseRegistry(OpenGaussMilvusClient client) {
        String seed = "seed_db_" + UUID.randomUUID().toString().replace("-", "").substring(0, 12);
        client.createDatabase(CreateDatabaseReq.builder().databaseName(seed).build());
        client.dropDatabase(DropDatabaseReq.builder().databaseName(seed).build());
    }

    private long schemas(Statement sql) throws Exception {
        try (ResultSet rows =
                sql.executeQuery(
                        "SELECT count(*) FROM pg_catalog.pg_namespace WHERE nspname LIKE"
                            + " '_og_mj_db_%'")) {
            assertTrue(rows.next());
            return rows.getLong(1);
        }
    }
}
