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

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.vector.request.UpsertReq;

import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.FieldDefinition;

import java.math.BigDecimal;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

/**
 * Merges bounded partial entities while the caller owns the collection write lock.
 *
 * @since 0.1.0
 */
final class PartialUpdater {
    private static final Gson JSON =
            new GsonBuilder()
                    .serializeNulls()
                    .registerTypeHierarchyAdapter(
                            java.nio.ByteBuffer.class,
                            (com.google.gson.JsonSerializer<java.nio.ByteBuffer>)
                                    (value, type, context) -> VectorCodec.bytes(value))
                    .create();

    private final PersistentCatalog catalog;
    private final org.opengauss.milvus.partition.PartitionScope scope;

    PartialUpdater(PersistentCatalog catalog, org.opengauss.milvus.partition.PartitionScope scope) {
        this.catalog = catalog;
        this.scope = scope;
    }

    List<JsonObject> merge(
            SqlContext sql,
            CollectionDefinition collection,
            List<JsonObject> rows,
            List<Object> keys,
            List<UpsertReq.FieldPartialUpdateOp> requested)
            throws SQLException {
        Map<String, UpsertReq.FieldPartialUpdateOp.OpType> operations =
                operations(collection, requested);
        Set<String> expected = presence(collection, rows.get(0));
        List<JsonObject> result = new ArrayList<>();
        for (int index = 0; index < rows.size(); index++) {
            JsonObject row = rows.get(index);
            Checks.require(
                    expected.equals(presence(collection, row)),
                    "Partial update requires the same declared fields in every entity");
            Optional<JsonObject> previous = read(sql, collection, keys.get(index));
            Checks.require(
                    !collection.primary().isAutoId() || previous.isPresent(),
                    "AutoID partial update requires an existing entity");
            JsonObject merged = previous.orElseGet(JsonObject::new);
            apply(collection, merged, row, operations);
            result.add(merged);
        }
        return result;
    }

    private Set<String> presence(CollectionDefinition collection, JsonObject row) {
        Set<String> names = new HashSet<>();
        for (FieldDefinition field : collection.storageFields()) {
            if (row.has(field.getName())) {
                names.add(field.getName());
            }
        }
        return names;
    }

    private Optional<JsonObject> read(SqlContext sql, CollectionDefinition collection, Object key)
            throws SQLException {
        Projection projection = Projection.of(collection, Collections.singletonList("*"), true);
        List<Object> bindings = new ArrayList<>(scope.parameters());
        bindings.add(key);
        return sql.query(
                "SELECT "
                        + projection.columns()
                        + " FROM "
                        + catalog.table(collection)
                        + " WHERE "
                        + RowSelection.visible(collection)
                        + " AND ("
                        + scope.predicate()
                        + ") AND "
                        + PersistentCatalog.quote(collection.primary().column())
                        + "=? ORDER BY \"_og_row_id\" DESC LIMIT 1",
                result -> {
                    if (!result.next()) {
                        return Optional.empty();
                    }
                    JsonObject entity =
                            JSON.toJsonTree(projection.decodeFields(result, 1)).getAsJsonObject();
                    if (collection.hasDynamic()) {
                        for (Map.Entry<String, JsonElement> field : projection.readDynamic(result, 1).entrySet()) {
                            if (!entity.has(field.getKey())) {
                                entity.add(field.getKey(), field.getValue());
                            }
                        }
                    }
                    return Optional.of(entity);
                },
                bindings);
    }

    private Map<String, UpsertReq.FieldPartialUpdateOp.OpType> operations(
            CollectionDefinition collection, List<UpsertReq.FieldPartialUpdateOp> requested) {
        Map<String, UpsertReq.FieldPartialUpdateOp.OpType> result = new HashMap<>();
        if (requested == null) {
            return result;
        }
        Checks.require(requested.size() <= 64, "At most 64 field operations are supported");
        for (UpsertReq.FieldPartialUpdateOp operation : requested) {
            Checks.require(
                    operation != null && operation.getOpType() != null,
                    "Field operation and type are required");
            FieldDefinition field = collection.field(operation.getFieldName());
            Checks.require(
                    !field.isPrimary() && !field.isFunctionOutput(),
                    "Field operations cannot replace primary or generated fields");
            Checks.require(
                    operation.getOpType() == UpsertReq.FieldPartialUpdateOp.OpType.REPLACE
                            || field.getType() == DataType.Array,
                    "Append and remove operations require a declared ARRAY field");
            Checks.require(
                    !result.containsKey(field.getName()),
                    "Duplicate field operations are unsupported");
            result.put(field.getName(), operation.getOpType());
        }
        return result;
    }

    private void apply(
            CollectionDefinition collection,
            JsonObject merged,
            JsonObject row,
            Map<String, UpsertReq.FieldPartialUpdateOp.OpType> operations) {
        for (String name : operations.keySet()) {
            Checks.require(row.has(name), "Field operation requires a payload in every entity");
        }
        for (String name : row.keySet()) {
            UpsertReq.FieldPartialUpdateOp.OpType operation =
                    operations.getOrDefault(name, UpsertReq.FieldPartialUpdateOp.OpType.REPLACE);
            if (operation == UpsertReq.FieldPartialUpdateOp.OpType.REPLACE) {
                merged.add(name, row.get(name));
            } else {
                merged.add(
                        name,
                        array(collection.field(name), merged.get(name), row.get(name), operation));
            }
        }
    }

    private JsonArray array(
            FieldDefinition field,
            JsonElement current,
            JsonElement patch,
            UpsertReq.FieldPartialUpdateOp.OpType operation) {
        Checks.require(
                patch != null && patch.isJsonArray(), "ARRAY operations require an array payload");
        JsonArray incoming = EntityCodec.normalizeArray(field, patch);
        JsonArray base =
                current == null || current.isJsonNull()
                        ? new JsonArray()
                        : current.getAsJsonArray();
        JsonArray result = new JsonArray();
        for (JsonElement value : base) {
            if (operation == UpsertReq.FieldPartialUpdateOp.OpType.ARRAY_APPEND
                    || !contains(incoming, value)) {
                result.add(value.deepCopy());
            }
        }
        if (operation == UpsertReq.FieldPartialUpdateOp.OpType.ARRAY_APPEND) {
            for (JsonElement value : incoming) {
                result.add(value.deepCopy());
            }
        }
        return result;
    }

    private boolean contains(JsonArray values, JsonElement expected) {
        for (JsonElement value : values) {
            boolean hasNumbers =
                    value.isJsonPrimitive()
                            && expected.isJsonPrimitive()
                            && value.getAsJsonPrimitive().isNumber()
                            && expected.getAsJsonPrimitive().isNumber();
            if (hasNumbers
                    ? new BigDecimal(value.getAsString())
                                    .compareTo(new BigDecimal(expected.getAsString()))
                            == 0
                    : value.equals(expected)) {
                return true;
            }
        }
        return false;
    }
}
