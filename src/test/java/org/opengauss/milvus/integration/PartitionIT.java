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
import io.milvus.v2.service.collection.request.GetLoadStateReq;
import io.milvus.v2.service.collection.request.ReleaseCollectionReq;
import io.milvus.v2.service.partition.request.CreatePartitionReq;
import io.milvus.v2.service.partition.request.DropPartitionReq;
import io.milvus.v2.service.partition.request.HasPartitionReq;
import io.milvus.v2.service.partition.request.ListPartitionsReq;
import io.milvus.v2.service.partition.request.LoadPartitionsReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.UpsertReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.Arrays;
import java.util.Collections;

/**
 * Verifies real partition migration and scoped rollback.
 *
 * @since 0.1.0
 */
public class PartitionIT {
    @Test
    public void rejectedMigrationRestoresLegacyRowsAndLeavesNoPartitionColumn() throws Exception {
        String name = "partition_migration";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            prepare(client, name);
            sql.execute("ALTER TABLE " + InsertIT.physical(name) + " DROP COLUMN __partition");
            sql.execute("UPDATE _og_milvus_java_collections SET definition="
                    + "jsonb_set(definition::jsonb, '{sql}', (definition::jsonb->'sql') - 'partitions')::text"
                    + " WHERE collection_name='" + name + "'");
            insert(client, name, null, 1, "before");
            sql.execute(
                    "ALTER TABLE _og_milvus_java_collections ADD CONSTRAINT reject_partition_format"
                        + " CHECK (collection_name <> 'partition_migration' OR NOT"
                        + " ((definition::jsonb->'sql') ? 'partitions'))");
            try {
                OpenGaussMilvusException failed =
                        assertThrows(
                                OpenGaussMilvusException.class,
                                () ->
                                        client.createPartition(
                                                CreatePartitionReq.builder()
                                                        .collectionName(name)
                                                        .partitionName("new_part")
                                                        .build()));
                assertEquals("23514", failed.getSqlState());
                String table = InsertIT.physical(name);
                assertEquals(
                        0,
                        scalar(
                                sql,
                                "SELECT count(*) FROM pg_attribute WHERE attrelid='"
                                        + table
                                        + "'::regclass AND attname='__partition' AND NOT"
                                        + " attisdropped"));
                assertEquals(
                        Collections.singletonList("_default"),
                        client.listPartitions(
                                ListPartitionsReq.builder().collectionName(name).build()));
                assertEquals("before", title(client, name, null, 1L));
            } finally {
                sql.execute(
                        "ALTER TABLE _og_milvus_java_collections DROP CONSTRAINT"
                                + " reject_partition_format");
            }
        }
    }

    @Test
    public void rejectedPartitionRemovalRestoresEveryDeletedPhysicalRow() throws Exception {
        String name = "partition_drop_rollback";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            preparePartition(client, name, "kept");
            insert(client, name, "kept", 1, "old");
            insert(client, name, "kept", 1, "latest");
            sql.execute(
                    "ALTER TABLE _og_milvus_java_collections ADD CONSTRAINT retain_partition CHECK"
                            + " (collection_name <> 'partition_drop_rollback' OR definition LIKE"
                            + " '%\"kept\":%')");
            try {
                OpenGaussMilvusException failed =
                        assertThrows(
                                OpenGaussMilvusException.class,
                                () ->
                                        client.dropPartition(
                                                DropPartitionReq.builder()
                                                        .collectionName(name)
                                                        .partitionName("kept")
                                                        .build()));
                assertEquals("23514", failed.getSqlState());
                assertEquals(
                        2,
                        scalar(
                                sql,
                                "SELECT count(*) FROM \""
                                        + InsertIT.physical(name)
                                        + "\" WHERE \"__partition\"='kept'"));
                load(client, name, "kept");
                assertEquals("latest", title(client, name, "kept", 1L));
            } finally {
                sql.execute(
                        "ALTER TABLE _og_milvus_java_collections DROP CONSTRAINT retain_partition");
            }
        }
    }

    @Test
    public void invalidLoadBatchNeverPartiallyPublishesReadAdmission() {
        String name = "partition_load_atomic";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            preparePartition(client, name, "first");
            client.createPartition(
                    CreatePartitionReq.builder()
                            .collectionName(name)
                            .partitionName("second")
                            .build());
            assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            client.loadPartitions(
                                    LoadPartitionsReq.builder()
                                            .collectionName(name)
                                            .partitionNames(Arrays.asList("first", "missing"))
                                            .build()));
            assertFalse(
                    client.getLoadState(
                            GetLoadStateReq.builder()
                                    .collectionName(name)
                                    .partitionName("first")
                                    .build()));
            assertFalse(
                    client.getLoadState(GetLoadStateReq.builder().collectionName(name).build()));
            load(client, name, "second");
            assertTrue(
                    client.getLoadState(
                            GetLoadStateReq.builder()
                                    .collectionName(name)
                                    .partitionName("second")
                                    .build()));
        }
    }

    @Test
    public void foreignKeyFailureProtectsDataAndPartitionRegistration() throws Exception {
        String name = "partition_foreign_key";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            preparePartition(client, name, "kept");
            insert(client, name, "kept", 1, "protected");
            String table = InsertIT.physical(name);
            sql.execute(
                    "CREATE TABLE partition_external_ref (row_id BIGINT REFERENCES \""
                            + table
                            + "\"(\"__row_id\"))");
            sql.execute(
                    "INSERT INTO partition_external_ref SELECT \"__row_id\" FROM \""
                            + table
                            + "\" WHERE \"__partition\"='kept'");
            try {
                OpenGaussMilvusException failed =
                        assertThrows(
                                OpenGaussMilvusException.class,
                                () ->
                                        client.dropPartition(
                                                DropPartitionReq.builder()
                                                        .collectionName(name)
                                                        .partitionName("kept")
                                                        .build()));
                assertEquals("23503", failed.getSqlState());
                assertTrue(
                        client.hasPartition(
                                HasPartitionReq.builder()
                                        .collectionName(name)
                                        .partitionName("kept")
                                        .build()));
                assertEquals(1, scalar(sql, "SELECT count(*) FROM \"" + table + "\""));
            } finally {
                sql.execute("DROP TABLE partition_external_ref");
            }
        }
    }

    @Test
    public void failedScopedBatchRestoresOtherPartitionAndMigration() throws Exception {
        String name = "partition_upsert_rollback";
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement()) {
            preparePartition(client, name, "target");
            insert(client, name, null, 1, "outside");
            insert(client, name, "target", 1, "inside");
            load(client, name, "target");
            String table = InsertIT.physical(name);
            sql.execute(
                    "ALTER TABLE \""
                            + table
                            + "\" ADD CONSTRAINT reject_partition_write CHECK (f102 <> 'bad')");
            try {
                OpenGaussMilvusException failed =
                        assertThrows(
                                OpenGaussMilvusException.class,
                                () ->
                                        client.upsert(
                                                UpsertReq.builder()
                                                        .collectionName(name)
                                                        .partitionName("target")
                                                        .data(
                                                                Arrays.asList(
                                                                        InsertIT.row(1, "changed"),
                                                                        InsertIT.row(2, "bad")))
                                                        .build()));
                assertEquals("23514", failed.getSqlState());
                assertEquals("inside", title(client, name, "target", 1L));
                load(client, name, "_default");
                assertEquals("outside", title(client, name, "_default", 1L));
                assertEquals(2, scalar(sql, "SELECT count(*) FROM \"" + table + "\""));
            } finally {
                sql.execute("ALTER TABLE \"" + table + "\" DROP CONSTRAINT reject_partition_write");
            }
        }
    }

    private void prepare(OpenGaussMilvusClient client, String name) {
        client.createCollection(SchemaTest.request(name, DataType.Int64, false));
        QueryIT.load(client, name);
    }

    private void preparePartition(OpenGaussMilvusClient client, String name, String partition) {
        prepare(client, name);
        client.releaseCollection(ReleaseCollectionReq.builder().collectionName(name).build());
        client.createPartition(
                CreatePartitionReq.builder().collectionName(name).partitionName(partition).build());
    }

    private void insert(
            OpenGaussMilvusClient client, String name, String partition, long key, String title) {
        client.insert(
                InsertReq.builder()
                        .collectionName(name)
                        .partitionName(partition)
                        .data(Collections.singletonList(InsertIT.row(key, title)))
                        .build());
    }

    private void load(OpenGaussMilvusClient client, String name, String partition) {
        client.loadPartitions(
                LoadPartitionsReq.builder()
                        .collectionName(name)
                        .partitionNames(Collections.singletonList(partition))
                        .build());
    }

    private String title(OpenGaussMilvusClient client, String name, String partition, Long key) {
        return String.class.cast(
                client.query(
                                QueryReq.builder()
                                        .collectionName(name)
                                        .partitionNames(
                                                partition == null
                                                        ? Collections.emptyList()
                                                        : Collections.singletonList(partition))
                                        .ids(Collections.singletonList(key))
                                        .outputFields(Collections.singletonList("title"))
                                        .build())
                        .getQueryResults()
                        .get(0)
                        .getEntity()
                        .get("title"));
    }

    private int scalar(Statement sql, String command) throws Exception {
        try (ResultSet rows = sql.executeQuery(command)) {
            rows.next();
            return rows.getInt(1);
        }
    }
}
