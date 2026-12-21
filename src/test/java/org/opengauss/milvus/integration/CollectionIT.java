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
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.DescribeCollectionReq;
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.collection.request.HasCollectionReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.ResultSet;
import java.sql.Statement;

/**
 * Real-database collection lifecycle, rollback and ownership checks.
 *
 * @since 0.1.0
 */
@org.junit.FixMethodOrder(org.junit.runners.MethodSorters.NAME_ASCENDING)
public class CollectionIT {
    @Test
    public void aFirstUseFromIndependentClientsIsSerialized() throws Exception {
        java.util.concurrent.CountDownLatch ready = new java.util.concurrent.CountDownLatch(2);
        java.util.concurrent.CountDownLatch start = new java.util.concurrent.CountDownLatch(1);
        java.util.concurrent.Callable<Integer> operation =
                () -> {
                    try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
                        ready.countDown();
                        if (!start.await(15, java.util.concurrent.TimeUnit.SECONDS)) {
                            throw new AssertionError("concurrent test did not start");
                        }
                        return client.listCollections().getCollectionNames().size();
                    }
                };
        java.util.concurrent.ExecutorService workers =
                org.opengauss.milvus.TestConnections.fixedPool(2);
        try {
            java.util.concurrent.Future<Integer> first = workers.submit(operation);
            java.util.concurrent.Future<Integer> second = workers.submit(operation);
            assertTrue(ready.await(15, java.util.concurrent.TimeUnit.SECONDS));
            start.countDown();
            assertEquals(Integer.valueOf(0), first.get(30, java.util.concurrent.TimeUnit.SECONDS));
            assertEquals(Integer.valueOf(0), second.get(30, java.util.concurrent.TimeUnit.SECONDS));
        } finally {
            start.countDown();
            workers.shutdownNow();
            assertTrue(workers.awaitTermination(30, java.util.concurrent.TimeUnit.SECONDS));
        }
    }

    @Test
    public void metadataSurvivesClientsAndDescribeReturnsIndependentSchema() throws Exception {
        String name = "persisted_collection";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            assertFalse(client.getServerVersion().isEmpty());
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            assertTrue(
                    client.hasCollection(HasCollectionReq.builder().collectionName(name).build()));
            assertTrue(client.listCollections().getCollectionNames().contains(name));
        }
        try (OpenGaussMilvusClient reopened = IntegrationSupport.client()) {
            DescribeCollectionReq request =
                    DescribeCollectionReq.builder().collectionName(name).build();
            assertEquals("custom_key", reopened.describeCollection(request).getPrimaryFieldName());
            assertEquals(
                    2,
                    reopened.describeCollection(request)
                            .getCollectionSchema()
                            .getFieldSchemaList()
                            .get(1)
                            .getDimension()
                            .intValue());
            long identity = reopened.describeCollection(request).getCollectionID();
            reopened.describeCollection(request).getCollectionSchema().getFieldSchemaList().clear();
            assertEquals(3, reopened.describeCollection(request).getFieldNames().size());
            assertEquals(
                    identity, reopened.describeCollection(request).getCollectionID().longValue());
            reopened.dropCollection(DropCollectionReq.builder().collectionName(name).build());
            reopened.dropCollection(DropCollectionReq.builder().collectionName(name).build());
            assertFalse(
                    reopened.hasCollection(
                            HasCollectionReq.builder().collectionName(name).build()));
        }
    }

    @Test
    public void failureAfterPhysicalDdlRollsBackStorageAndDirectory() throws Exception {
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement statement = observer.createStatement()) {
            String seed = "seed_catalog_for_rollback";
            client.createCollection(SchemaTest.request(seed, DataType.Int64, false));
            client.dropCollection(DropCollectionReq.builder().collectionName(seed).build());
            statement.execute(
                    "ALTER TABLE _og_milvus_java_collections ADD CONSTRAINT reject_create "
                            + "CHECK (collection_name <> 'rollback_collection')");
            long before = tableCount(statement);
            verifyRollback(client, statement);
            assertEquals(before, tableCount(statement));
            assertFalse(
                    client.hasCollection(
                            HasCollectionReq.builder()
                                    .collectionName("rollback_collection")
                                    .build()));
        }
    }

    private void verifyRollback(OpenGaussMilvusClient client, Statement statement)
            throws Exception {
        try {
            client.createCollection(
                    SchemaTest.request("rollback_collection", DataType.Int64, false));
            fail("catalog failure must abort the physical CREATE TABLE");
        } catch (OpenGaussMilvusException expected) {
            assertEquals("23514", expected.getSqlState());
            assertEquals("rolled_back", expected.getCommitOutcome());
        } finally {
            statement.execute(
                    "ALTER TABLE _og_milvus_java_collections DROP CONSTRAINT reject_create");
        }
    }

    @Test
    public void ordinaryTablesAreNeverAdoptedOrDropped() throws Exception {
        try (Connection observer = IntegrationSupport.observer();
                Statement statement = observer.createStatement();
                OpenGaussMilvusClient client = IntegrationSupport.client()) {
            statement.execute("CREATE TABLE unrelated_table (id INTEGER)");
            assertFalse(
                    client.hasCollection(
                            HasCollectionReq.builder().collectionName("unrelated_table").build()));
            client.dropCollection(
                    DropCollectionReq.builder().collectionName("unrelated_table").build());
            statement.execute("INSERT INTO unrelated_table VALUES (1)");
            statement.execute("DROP TABLE unrelated_table");
        }
    }

    @Test
    public void externalViewPreventsDropWithoutInvalidatingIt() throws Exception {
        String name = "view_dependency";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement statement = observer.createStatement()) {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            String physical;
            try (ResultSet rows =
                    statement.executeQuery(
                            "SELECT definition FROM _og_milvus_java_collections "
                                    + "WHERE collection_name='view_dependency'")) {
                rows.next();
                physical =
                        org.opengauss.milvus.schema.CollectionDefinition.fromJson(rows.getString(1))
                                .getTableName();
            }
            statement.execute("CREATE VIEW dependent_view AS SELECT * FROM \"" + physical + "\"");
            try {
                client.dropCollection(DropCollectionReq.builder().collectionName(name).build());
                fail("external view must prevent drop");
            } catch (OpenGaussMilvusException expected) {
                assertTrue(
                        client.hasCollection(
                                HasCollectionReq.builder().collectionName(name).build()));
            }
            statement.executeQuery("SELECT * FROM dependent_view").close();
            statement.execute("DROP VIEW dependent_view");
            client.dropCollection(DropCollectionReq.builder().collectionName(name).build());
        }
    }

    @Test
    public void dropCollectionCleansDirectoryWhenPhysicalTableIsAlreadyMissing() throws Exception {
        String name = "missing_physical_table";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement statement = observer.createStatement()) {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            String physical = InsertIT.physical(name);
            statement.execute("DROP TABLE \"" + physical + "\" RESTRICT");
            client.dropCollection(DropCollectionReq.builder().collectionName(name).build());
            assertFalse(client.hasCollection(HasCollectionReq.builder().collectionName(name).build()));
        }
    }

    @Test
    public void dropCollectionRespectsExternalSequenceAndMatViewDependencies() throws Exception {
        String name = "restricted_dependencies";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement statement = observer.createStatement()) {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            String physical = InsertIT.physical(name);
            statement.execute("CREATE MATERIALIZED VIEW dependent_mv AS SELECT * FROM \"" + physical + "\"");
            try {
                try {
                    client.dropCollection(DropCollectionReq.builder().collectionName(name).build());
                    fail("materialized view must prevent drop");
                } catch (OpenGaussMilvusException expected) {
                    assertEquals("2BP01", expected.getSqlState());
                    assertTrue(client.hasCollection(HasCollectionReq.builder().collectionName(name).build()));
                }
            } finally {
                statement.execute("DROP MATERIALIZED VIEW IF EXISTS dependent_mv");
            }
            String sequence = physical + "___row_id_seq";
            statement.execute("CREATE TABLE external_seq_user (x BIGINT DEFAULT nextval('\""
                    + sequence + "\"'::regclass), note TEXT)");
            try {
                try {
                    client.dropCollection(DropCollectionReq.builder().collectionName(name).build());
                    fail("external owned-sequence dependency must prevent drop");
                } catch (OpenGaussMilvusException expected) {
                    assertEquals("2BP01", expected.getSqlState());
                    assertTrue(client.hasCollection(HasCollectionReq.builder().collectionName(name).build()));
                }
                statement.execute("INSERT INTO external_seq_user (note) VALUES ('ok')");
            } finally {
                statement.execute("DROP TABLE IF EXISTS external_seq_user");
            }
            client.dropCollection(DropCollectionReq.builder().collectionName(name).build());
            assertFalse(client.hasCollection(HasCollectionReq.builder().collectionName(name).build()));
        }
    }

    @Test
    public void dropCollectionRejectsExternalRelationAtMissingBm25CorpusName() throws Exception {
        String name = "bm25_missing_external_conflict";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement statement = observer.createStatement()) {
            Bm25IT.prepare(client, name);
            String physical = InsertIT.physical(name);
            String corpus = physical + "_bm25";
            statement.execute("DROP TABLE \"" + corpus + "\" RESTRICT");
            statement.execute("DROP TABLE \"" + physical + "\" RESTRICT");
            verifyExternalTableBlocksDrop(client, statement, name, corpus);
            verifyExternalViewBlocksDrop(client, statement, name, corpus);
            client.dropCollection(DropCollectionReq.builder().collectionName(name).build());
            assertFalse(client.hasCollection(HasCollectionReq.builder().collectionName(name).build()));
        }
    }

    private static void verifyExternalTableBlocksDrop(
            OpenGaussMilvusClient client, Statement statement, String name, String corpus)
            throws Exception {
        statement.execute("CREATE TABLE \"" + corpus + "\" (x INTEGER)");
        statement.execute("INSERT INTO \"" + corpus + "\" VALUES (7)");
        try {
            try {
                client.dropCollection(DropCollectionReq.builder().collectionName(name).build());
                fail("external unmarked table at BM25 corpus name must prevent drop");
            } catch (OpenGaussMilvusException expected) {
                assertTrue(expected.getMessage().contains("BM25 corpus ownership is invalid"));
                assertTrue(client.hasCollection(HasCollectionReq.builder().collectionName(name).build()));
            }
            try (ResultSet rows = statement.executeQuery("SELECT x FROM \"" + corpus + "\"")) {
                assertTrue(rows.next());
                assertEquals(7, rows.getInt(1));
            }
        } finally {
            statement.execute("DROP TABLE IF EXISTS \"" + corpus + "\" RESTRICT");
        }
    }

    private static void verifyExternalViewBlocksDrop(
            OpenGaussMilvusClient client, Statement statement, String name, String corpus)
            throws Exception {
        statement.execute("CREATE VIEW \"" + corpus + "\" AS SELECT 9 AS v");
        try {
            try {
                client.dropCollection(DropCollectionReq.builder().collectionName(name).build());
                fail("external view at BM25 corpus name must prevent drop");
            } catch (OpenGaussMilvusException expected) {
                assertTrue(expected.getMessage().contains("BM25 corpus ownership is invalid"));
                assertTrue(client.hasCollection(HasCollectionReq.builder().collectionName(name).build()));
            }
            try (ResultSet rows = statement.executeQuery("SELECT v FROM \"" + corpus + "\"")) {
                assertTrue(rows.next());
                assertEquals(9, rows.getInt(1));
            }
        } finally {
            statement.execute("DROP VIEW IF EXISTS \"" + corpus + "\" RESTRICT");
        }
    }

    private long tableCount(Statement statement) throws Exception {
        try (ResultSet result =
                statement.executeQuery(
                        "SELECT count(*) FROM pg_tables WHERE schemaname=current_schema()")) {
            result.next();
            return result.getLong(1);
        }
    }
}
