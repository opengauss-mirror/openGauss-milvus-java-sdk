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

import io.milvus.v2.service.collection.request.DescribeCollectionReq;
import io.milvus.v2.service.collection.request.HasCollectionReq;
import io.milvus.v2.service.collection.request.RenameCollectionReq;
import io.milvus.v2.service.database.request.CreateDatabaseReq;
import io.milvus.v2.service.database.request.DropDatabaseReq;
import io.milvus.v2.service.utility.request.AlterAliasReq;
import io.milvus.v2.service.utility.request.CreateAliasReq;
import io.milvus.v2.service.utility.request.DescribeAliasReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;

import java.sql.Connection;
import java.sql.Statement;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Future;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;

/**
 * Verifies real alias rollback, external ownership and concurrent namespace publication.
 *
 * @since 0.1.0
 */
public class AliasIT {
    @Test
    public void rejectedRetargetPreservesTheOldStableTarget() throws Exception {
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            prepare(client, "alias_rollback_a");
            prepare(client, "alias_rollback_b");
            client.createAlias(
                    CreateAliasReq.builder()
                            .collectionName("alias_rollback_a")
                            .alias("rollback_alias")
                            .build());
            String table = InsertIT.physical("alias_rollback_a");
            sql.execute(
                    "ALTER TABLE _og_milvus_java_aliases ADD CONSTRAINT reject_alias_target CHECK"
                            + " (alias_name <> 'rollback_alias' OR target_table='"
                            + table
                            + "')");
            try {
                OpenGaussMilvusException failure =
                        assertThrows(
                                OpenGaussMilvusException.class,
                                () ->
                                        client.alterAlias(
                                                AlterAliasReq.builder()
                                                        .collectionName("alias_rollback_b")
                                                        .alias("rollback_alias")
                                                        .build()));
                assertEquals("23514", failure.getSqlState());
                assertEquals(
                        "alias_rollback_a",
                        client.describeAlias(
                                        DescribeAliasReq.builder().alias("rollback_alias").build())
                                .getCollectionName());
            } finally {
                sql.execute(
                        "ALTER TABLE _og_milvus_java_aliases DROP CONSTRAINT reject_alias_target");
            }
        }
    }

    @Test
    public void failedRenameRetainsIdentityAliasesAndPhysicalStorage() throws Exception {
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            prepare(client, "rename_rollback");
            client.createAlias(
                    CreateAliasReq.builder()
                            .collectionName("rename_rollback")
                            .alias("rename_pointer")
                            .build());
            Long identity =
                    client.describeCollection(
                                    DescribeCollectionReq.builder()
                                            .collectionName("rename_rollback")
                                            .build())
                            .getCollectionID();
            sql.execute(
                    "ALTER TABLE _og_milvus_java_collections ADD CONSTRAINT reject_rename"
                            + " CHECK (collection_name <> 'rename_rejected')");
            try {
                OpenGaussMilvusException failure =
                        assertThrows(
                                OpenGaussMilvusException.class,
                                () ->
                                        client.renameCollection(
                                                RenameCollectionReq.builder()
                                                        .collectionName("rename_rollback")
                                                        .newCollectionName("rename_rejected")
                                                        .build()));
                assertEquals("23514", failure.getSqlState());
                assertEquals(
                        identity,
                        client.describeCollection(
                                        DescribeCollectionReq.builder()
                                                .collectionName("rename_pointer")
                                                .build())
                                .getCollectionID());
                assertFalse(
                        client.hasCollection(
                                HasCollectionReq.builder()
                                        .collectionName("rename_rejected")
                                        .build()));
                assertTrue(InsertIT.physical("rename_rollback").startsWith("_og_mj_"));
            } finally {
                sql.execute(
                        "ALTER TABLE _og_milvus_java_collections DROP CONSTRAINT reject_rename");
            }
        }
    }

    @Test
    public void unmarkedAliasDirectoryBlocksDatabaseDeletionAndIsNeverAdopted() throws Exception {
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            String database = "alias_external_db";
            client.createDatabase(CreateDatabaseReq.builder().databaseName(database).build());
            String schema = DatabaseIT.physical(observer, database);
            String external = "\"" + schema + "\"._og_milvus_java_aliases";
            sql.execute("CREATE TABLE " + external + " (payload TEXT)");
            try {
                OpenGaussMilvusException failure = assertThrows(
                        OpenGaussMilvusException.class,
                        () ->
                                client.dropDatabase(
                                        DropDatabaseReq.builder().databaseName(database).build()));
                assertTrue(failure.getMessage().contains("Unknown alias catalog ownership"));
                assertTrue(client.listDatabases().getDatabaseNames().contains(database));
                sql.execute("INSERT INTO " + external + " VALUES ('still owned externally')");
            } finally {
                sql.execute("DROP TABLE " + external);
                client.dropDatabase(DropDatabaseReq.builder().databaseName(database).build());
            }
        }
    }

    @Test
    public void concurrentAliasPublicationNeverOverwritesTheWinner() throws Exception {
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            prepare(client, "race_alias_a");
            prepare(client, "race_alias_b");
        }
        ThreadPoolExecutor workers =
                new ThreadPoolExecutor(
                        2,
                        2,
                        0L,
                        TimeUnit.MILLISECONDS,
                        new ArrayBlockingQueue<Runnable>(2),
                        new ThreadPoolExecutor.AbortPolicy());
        CountDownLatch start = new CountDownLatch(1);
        try {
            Future<Boolean> first = workers.submit(() -> publish(start, "race_alias_a"));
            Future<Boolean> second = workers.submit(() -> publish(start, "race_alias_b"));
            start.countDown();
            boolean isFirst = first.get(10, TimeUnit.SECONDS);
            boolean isSecond = second.get(10, TimeUnit.SECONDS);
            assertTrue(isFirst != isSecond);
            try (OpenGaussMilvusClient reopened = IntegrationSupport.client()) {
                assertEquals(
                        isFirst ? "race_alias_a" : "race_alias_b",
                        reopened.describeAlias(
                                        DescribeAliasReq.builder().alias("race_alias").build())
                                .getCollectionName());
            }
        } finally {
            workers.shutdownNow();
            assertTrue(workers.awaitTermination(5, TimeUnit.SECONDS));
        }
    }

    private boolean publish(CountDownLatch start, String name) throws Exception {
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            assertTrue(start.await(5, TimeUnit.SECONDS));
            try {
                client.createAlias(
                        CreateAliasReq.builder().collectionName(name).alias("race_alias").build());
                return true;
            } catch (OpenGaussMilvusException rejected) {
                return false;
            }
        }
    }

    @Test
    public void reopenedClientKeepsRenameIdentityAndRejectsCrossDatabaseMoves() {
        Long identity;
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            prepare(client, "rename_reopen");
            client.createAlias(
                    CreateAliasReq.builder()
                            .collectionName("rename_reopen")
                            .alias("reopen_alias")
                            .build());
            identity =
                    client.describeCollection(
                                    DescribeCollectionReq.builder()
                                            .collectionName("rename_reopen")
                                            .build())
                            .getCollectionID();
            assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            client.renameCollection(
                                    RenameCollectionReq.builder()
                                            .collectionName("rename_reopen")
                                            .newCollectionName("moved")
                                            .targetDbName("other_database")
                                            .build()));
            client.renameCollection(
                    RenameCollectionReq.builder()
                            .collectionName("rename_reopen")
                            .newCollectionName("renamed_reopen")
                            .build());
        }
        try (OpenGaussMilvusClient reopened = IntegrationSupport.client()) {
            assertEquals(
                    identity,
                    reopened.describeCollection(
                                    DescribeCollectionReq.builder()
                                            .collectionName("reopen_alias")
                                            .build())
                            .getCollectionID());
            assertEquals(
                    "renamed_reopen",
                    reopened.describeAlias(DescribeAliasReq.builder().alias("reopen_alias").build())
                            .getCollectionName());
        }
    }

    private void prepare(OpenGaussMilvusClient client, String name) {
        client.createCollection(
                org.opengauss.milvus.schema.SchemaTest.request(
                        name, io.milvus.v2.common.DataType.Int64, false));
        QueryIT.load(client, name);
    }
}
