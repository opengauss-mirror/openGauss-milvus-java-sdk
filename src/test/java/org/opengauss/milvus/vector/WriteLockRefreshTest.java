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

package org.opengauss.milvus.vector;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.AddCollectionFieldReq;
import io.milvus.v2.service.vector.request.DeleteReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.UpsertReq;
import io.milvus.v2.service.vector.response.DeleteResp;
import io.milvus.v2.service.vector.response.InsertResp;
import io.milvus.v2.service.vector.response.UpsertResp;
import io.milvus.v2.utils.SchemaUtils;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.SchemaTest;

import java.util.Collections;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Verifies post-lock metadata refresh and storage identity checks in write paths.
 *
 * @since 0.1.0
 */
public class WriteLockRefreshTest {
    @Test
    public void insertRejectsRecreatedOrDroppedCollectionAfterAcquiringLock() {
        CollectionDefinition initial = baseCollection("insert_recreate_guard");
        CollectionDefinition recreated = baseCollection("insert_recreate_guard");
        assertFalse(initial.getTableName().equals(recreated.getTableName()));

        AtomicReference<Optional<CollectionDefinition>> current =
                new AtomicReference<>(Optional.of(initial));
        VectorSqlStubs.Harness harness = new VectorSqlStubs.Harness()
                .collectionSupplier(current::get)
                .onLock(sql -> current.set(Optional.of(recreated)));

        try (JdbcSession session = harness.openSession("insert_recreate_guard")) {
            EntityWriter writer = new EntityWriter(session);
            OpenGaussMilvusException replaced = assertThrows(
                    OpenGaussMilvusException.class,
                    () -> writer.insert(InsertReq.builder()
                            .collectionName(initial.getName())
                            .data(Collections.singletonList(row(1L, null)))
                            .build()));
            assertTrue(replaced.getMessage().contains("identity changed"));
            assertFalse(hasDml(harness.executed()));

            current.set(Optional.of(initial));
            harness.onLock(sql -> current.set(Optional.empty()));
            OpenGaussMilvusException dropped = assertThrows(
                    OpenGaussMilvusException.class,
                    () -> writer.insert(InsertReq.builder()
                            .collectionName(initial.getName())
                            .data(Collections.singletonList(row(2L, null)))
                            .build()));
            assertTrue(dropped.getMessage().contains("Collection does not exist"));
            assertFalse(hasDml(harness.executed()));
        }
    }

    @Test
    public void insertUsesPostLockSchemaForEncodingAndPartitionValidation() {
        CollectionDefinition initial = baseCollection("insert_post_lock_schema");
        CollectionDefinition evolved = withExtraFieldAndPartition(initial, "extra", "p2");

        AtomicReference<Optional<CollectionDefinition>> current =
                new AtomicReference<>(Optional.of(initial));
        VectorSqlStubs.Harness harness = new VectorSqlStubs.Harness()
                .collectionSupplier(current::get)
                .onLock(sql -> current.set(Optional.of(evolved)))
                .rowsProvider(recorded -> recorded.sql.startsWith("INSERT INTO ")
                        ? Collections.singletonList(new Object[] {1L})
                        : Collections.emptyList());

        try (JdbcSession session = harness.openSession("insert_post_lock_schema")) {
            EntityWriter writer = new EntityWriter(session);
            InsertResp resp = writer.insert(InsertReq.builder()
                    .collectionName(initial.getName())
                    .partitionName("p2")
                    .data(Collections.singletonList(row(1L, 42L)))
                    .build());
            assertEquals(1L, resp.getInsertCnt());
            VectorSqlStubs.RecordedSql insertSql = findByPrefix(harness.executed(), "INSERT INTO ");
            assertTrue(insertSql.sql.contains(initial.getTableName()));
            assertTrue(insertSql.bindings.contains(42L));
            assertTrue(insertSql.bindings.contains("p2"));
        }
    }

    @Test
    public void upsertRejectsRecreatedTableAndUsesPostLockPartitionAndLoadState() {
        CollectionDefinition initial = baseCollection("upsert_post_lock_guard");
        CollectionDefinition recreated = baseCollection("upsert_post_lock_guard");
        CollectionDefinition evolved = withExtraFieldAndPartition(initial, "extra", "p2");

        AtomicReference<Optional<CollectionDefinition>> current =
                new AtomicReference<>(Optional.of(initial));
        VectorSqlStubs.Harness harness = new VectorSqlStubs.Harness()
                .collectionSupplier(current::get)
                .onLock(sql -> current.set(Optional.of(recreated)));

        try (JdbcSession session = harness.openSession("upsert_post_lock_guard")) {
            EntityUpserter upserter = new EntityUpserter(session);
            OpenGaussMilvusException replaced = assertThrows(
                    OpenGaussMilvusException.class,
                    () -> upserter.upsert(UpsertReq.builder()
                            .collectionName(initial.getName())
                            .data(Collections.singletonList(row(1L, null)))
                            .build()));
            assertTrue(replaced.getMessage().contains("identity changed"));
            assertFalse(hasDml(harness.executed()));

            // Partial update must check loaded state AFTER acquiring the storage lock.
            CollectionDefinition unloaded = initial.withPartitionLoading(
                    Collections.singletonList("_default"), false);
            current.set(Optional.of(initial));
            harness.onLock(sql -> current.set(Optional.of(unloaded)));
            OpenGaussMilvusException notLoaded = assertThrows(
                    OpenGaussMilvusException.class,
                    () -> upserter.upsert(UpsertReq.builder()
                            .collectionName(initial.getName())
                            .partialUpdate(true)
                            .data(Collections.singletonList(row(1L, null)))
                            .build()));
            assertTrue(notLoaded.getMessage().contains("loaded target partition"));
            assertFalse(hasDml(harness.executed()));

            // Schema and partition added before lock must be visible to upsert encoding and scope.
            current.set(Optional.of(initial));
            harness.onLock(sql -> current.set(Optional.of(evolved)))
                    .rowsProvider(recorded -> recorded.sql.startsWith("INSERT INTO ")
                            ? Collections.singletonList(new Object[] {1L})
                            : Collections.emptyList());
            UpsertResp resp = upserter.upsert(UpsertReq.builder()
                    .collectionName(initial.getName())
                    .partitionName("p2")
                    .data(Collections.singletonList(row(1L, 99L)))
                    .build());
            assertEquals(1L, resp.getUpsertCnt());
            VectorSqlStubs.RecordedSql insertSql = findByPrefix(harness.executed(), "INSERT INTO ");
            assertTrue(insertSql.bindings.contains(99L));
            assertTrue(insertSql.bindings.contains("p2"));
        }
    }

    @Test
    public void deleteAndTruncateRejectRecreatedTableAndUsePostLockSelection() {
        CollectionDefinition initial = baseCollection("delete_post_lock_guard");
        CollectionDefinition recreated = baseCollection("delete_post_lock_guard");
        CollectionDefinition evolved = withExtraFieldAndPartition(initial, "tag", "p2");

        AtomicReference<Optional<CollectionDefinition>> current =
                new AtomicReference<>(Optional.of(initial));
        VectorSqlStubs.Harness harness = new VectorSqlStubs.Harness()
                .collectionSupplier(current::get)
                .onLock(sql -> current.set(Optional.of(recreated)));

        try (JdbcSession session = harness.openSession("delete_post_lock_guard")) {
            EntityDeleter deleter = new EntityDeleter(session);
            OpenGaussMilvusException replacedDelete = assertThrows(
                    OpenGaussMilvusException.class,
                    () -> deleter.delete(DeleteReq.builder()
                            .collectionName(initial.getName())
                            .ids(Collections.singletonList(1L))
                            .build()));
            assertTrue(replacedDelete.getMessage().contains("identity changed"));
            assertFalse(hasDml(harness.executed()));

            current.set(Optional.of(initial));
            OpenGaussMilvusException replacedTruncate = assertThrows(
                    OpenGaussMilvusException.class,
                    () -> deleter.truncate(initial.getName()));
            assertTrue(replacedTruncate.getMessage().contains("identity changed"));
            assertFalse(hasDml(harness.executed()));

            current.set(Optional.of(initial));
            harness.onLock(sql -> current.set(Optional.of(evolved)))
                    .rowsProvider(recorded -> recorded.sql.startsWith("SELECT count(DISTINCT ")
                            ? Collections.singletonList(new Object[] {1L})
                            : Collections.emptyList());
            DeleteResp resp = deleter.delete(DeleteReq.builder()
                    .collectionName(initial.getName())
                    .partitionName("p2")
                    .filter("tag == 7")
                    .build());
            assertEquals(1L, resp.getDeleteCnt());
            VectorSqlStubs.RecordedSql retireSql = findByPrefix(harness.executed(), "UPDATE ");
            assertTrue(retireSql.sql.contains(initial.getTableName()));
            assertTrue(retireSql.bindings.contains(7L));
            assertTrue(retireSql.bindings.contains("p2"));
        }
    }

    private static CollectionDefinition baseCollection(String name) {
        return CollectionDefinition.fromRequest(SchemaTest.request(name, DataType.Int64, false))
                .withPartitions(true);
    }

    private static CollectionDefinition withExtraFieldAndPartition(
            CollectionDefinition base, String fieldName, String partitionName) {
        AddCollectionFieldReq fieldReq = AddCollectionFieldReq.builder()
                .collectionName(base.getName())
                .fieldName(fieldName)
                .dataType(DataType.Int64)
                .isNullable(true)
                .build();
        return base.withAddedField(SchemaUtils.convertFieldReqToFieldSchema(fieldReq))
                .withPartition(partitionName, true);
    }

    private static JsonObject row(long id, Long extra) {
        JsonObject entity = new JsonObject();
        entity.addProperty("custom_key", id);
        JsonArray vec = new JsonArray();
        vec.add(1.0F);
        vec.add(0.0F);
        entity.add("embedding", vec);
        entity.addProperty("title", "r" + id);
        if (extra != null) {
            entity.addProperty("extra", extra);
        }
        return entity;
    }

    private static boolean hasDml(List<VectorSqlStubs.RecordedSql> recorded) {
        for (VectorSqlStubs.RecordedSql item : recorded) {
            if (item.sql.startsWith("INSERT ") || item.sql.startsWith("UPDATE ")
                    || item.sql.startsWith("DELETE ")) {
                return true;
            }
        }
        return false;
    }

    private static VectorSqlStubs.RecordedSql findByPrefix(
            List<VectorSqlStubs.RecordedSql> recorded, String prefix) {
        for (VectorSqlStubs.RecordedSql item : recorded) {
            if (item.sql.startsWith(prefix)) {
                return item;
            }
        }
        throw new AssertionError("No SQL statement found with prefix: " + prefix);
    }
}
