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

import com.google.gson.JsonObject;

import io.milvus.v2.service.vector.request.UpsertReq;
import io.milvus.v2.service.vector.response.UpsertResp;

import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;

import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * Complete entity replacement using the shared writer and one retirement transaction.
 *
 * @since 0.1.0
 */
public final class EntityUpserter {
    private final JdbcSession session;
    private final PersistentCatalog catalog;
    private final EntityWriter writer;

    /**
     * Binds replacement to the same catalog and writer as ordinary insertion.
     *
     * @param session the client's owned transaction session
     */
    public EntityUpserter(JdbcSession session) {
        this(session, org.opengauss.milvus.WriteOptions.DEFAULT);
    }

    /**
     * Binds replacement to the client's batch transfer configuration.
     *
     * @param session the client's owned transaction session
     * @param writeOptions the batch transfer and storage settings
     */
    public EntityUpserter(JdbcSession session, org.opengauss.milvus.WriteOptions writeOptions) {
        this.session = session;
        catalog = new PersistentCatalog(session);
        writer = new EntityWriter(session, writeOptions);
    }

    /**
     * Replaces full rows; AutoID input keys select old rows and new rows receive fresh IDs.
     *
     * @param request the official complete-replacement request
     * @return the official count and input-ordered persisted keys
     */
    public UpsertResp upsert(UpsertReq request) {
        Checks.database(request.getDatabaseName());
        Checks.require(request != null && request.getClass() == UpsertReq.class,
                "Custom UpsertReq subclasses are unsupported");
        UpsertReq defaults = UpsertReq.builder().build();
        Checks.require(Objects.equals(request.getRlsPrincipal(), defaults.getRlsPrincipal()),
                "Unsupported parameter: rlsPrincipal");
        Checks.require(Objects.equals(request.getSkipRls(), defaults.getSkipRls()),
                "Unsupported parameter: skipRls");
        Checks.require(
                request.getData() != null && request.getData().size() <= 10000,
                "Upsert requires a non-null batch of at most 10000 rows");
        Checks.require(
                request.isPartialUpdate()
                        || request.getFieldOps() == null
                        || request.getFieldOps().isEmpty(),
                "Field operations require partialUpdate");
        if (request.getData().isEmpty()) {
            return session.run(
                    sql ->
                            UpsertResp.builder()
                                    .upsertCnt(0L)
                                    .primaryKeys(Collections.emptyList())
                                    .cost(0L)
                                    .build());
        }
        return session.run(sql -> execute(sql, request));
    }

    private UpsertResp execute(SqlContext sql, UpsertReq request) throws SQLException {
        CollectionDefinition initial =
                catalog.lockSharedAndRequireForWrite(sql, request.getCollectionName());
        catalog.lockRows(sql, initial);
        CollectionDefinition collection = catalog.refreshLockedForWrite(
                sql, request.getCollectionName(), initial);
        String partition =
                org.opengauss.milvus.partition.PartitionScope.writeName(
                        collection, request.getPartitionName());
        org.opengauss.milvus.partition.PartitionScope scope =
                org.opengauss.milvus.partition.PartitionScope.mutation(collection, partition);
        Checks.require(
                !request.isPartialUpdate()
                        || new org.opengauss.milvus.partition.PartitionCatalog(catalog)
                                .loaded(sql, collection, partition),
                "Partial update requires a loaded target partition");
        boolean hasPreservedAutoId = request.isPartialUpdate() && collection.primary().isAutoId();
        List<Object> lookup = new ArrayList<>();
        List<JsonObject> input =
                prepareRows(collection, request.getData(), lookup, hasPreservedAutoId);
        List<JsonObject> merged =
                request.isPartialUpdate()
                        ? new PartialUpdater(catalog, scope)
                                .merge(sql, collection, input, lookup, request.getFieldOps())
                        : input;
        List<List<Object>> encoded = writer.encodeRows(collection, merged, hasPreservedAutoId);
        boolean shouldAllocateVarCharAutoId = EntityWriter.isVarCharAutoId(collection) && !hasPreservedAutoId;
        if (shouldAllocateVarCharAutoId) {
            writer.injectVarCharAutoIds(sql, collection, encoded);
        }
        EntityWriter.WriteBatch batch = new EntityWriter.WriteBatch(
                collection, encoded, hasPreservedAutoId || shouldAllocateVarCharAutoId, partition);
        return replaceBatch(sql, collection, lookup, scope, batch);
    }

    private UpsertResp replaceBatch(SqlContext sql, CollectionDefinition collection, List<Object> lookup,
            org.opengauss.milvus.partition.PartitionScope scope, EntityWriter.WriteBatch batch) throws SQLException {
        try (BinaryRows transfer = writer.allocateBinary(sql, batch).orElse(null)) {
            batch.prepare(transfer);
            retire(sql, collection, lookup, scope);
            List<Object> keys = writer.writeEncoded(sql, batch, transfer);
            return UpsertResp.builder().upsertCnt(keys.size()).primaryKeys(keys).cost(0L).build();
        }
    }

    private List<JsonObject> prepareRows(
            CollectionDefinition collection,
            List<JsonObject> rows,
            List<Object> lookup,
            boolean hasPreservedAutoId) {
        String primary = collection.primary().getName();
        Set<Object> distinct = new HashSet<>();
        List<JsonObject> prepared = new ArrayList<>();
        for (JsonObject row : rows) {
            Checks.require(
                    row != null && row.has(primary),
                    "Upsert requires a primary key in every entity");
            com.google.gson.JsonElement value = row.get(primary);
            Checks.require(value.isJsonPrimitive(), "Upsert primary key must be a scalar");
            Object key =
                    collection.primary().getType() == io.milvus.v2.common.DataType.VarChar
                            ? (value.getAsJsonPrimitive().isString() ? value.getAsString() : value)
                            : (value.getAsJsonPrimitive().isNumber()
                                    ? value.getAsBigDecimal()
                                    : value);
            Object encoded = RowSelection.primaryValue(collection.primary(), key);
            Checks.require(
                    distinct.add(encoded),
                    "Duplicate upsert primary keys are not allowed in the same batch");
            lookup.add(encoded);
            if (collection.primary().isAutoId() && !hasPreservedAutoId) {
                prepared.add(withoutPrimary(row, primary));
            } else {
                prepared.add(row);
            }
        }
        return prepared;
    }

    private static JsonObject withoutPrimary(JsonObject row, String primary) {
        // Hold only a shallow view. The encoder bounds nested values without mutating them.
        JsonObject entity = new JsonObject();
        for (String name : row.keySet()) {
            if (!primary.equals(name)) {
                entity.add(name, row.get(name));
            }
        }
        return entity;
    }

    private void retire(
            SqlContext sql,
            CollectionDefinition collection,
            List<Object> keys,
            org.opengauss.milvus.partition.PartitionScope scope)
            throws SQLException {
        List<Object> parameters = new ArrayList<>();
        String predicate = RowSelection.predicate(collection.primary(), keys, parameters);
        parameters.addAll(scope.parameters());
        RowSelection.retire(sql, catalog, collection,
                "(" + predicate + ") AND (" + scope.predicate() + ")", parameters);
    }
}
