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

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;

import io.milvus.v2.common.DataType;
import io.milvus.v2.exception.ErrorCode;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.response.InsertResp;

import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.WriteOptions;
import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.function.Bm25Catalog;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.partition.PartitionScope;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.FieldDefinition;

import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;

/**
 * Atomic batch writer with complete validation before the first inserted row.
 *
 * @since 0.1.0
 */
public final class EntityWriter {
    static final int MAX_TEXT_BATCH_ROWS = 500;
    static final int MAX_JDBC_PARAMETERS = 32767;
    static final int VARCHAR_DECIMAL_AUTO_ID_MIN_LENGTH = 20;
    static final int VARCHAR_BASE36_EXACT_MAX_LENGTH = 12;

    private final JdbcSession session;
    private final PersistentCatalog catalog;
    private final WriteOptions writeOptions;

    /**
     * Binds writes to the owning session and persistent namespace.
     *
     * @param session the owned serialized JDBC session
     */
    public EntityWriter(JdbcSession session) {
        this(session, WriteOptions.DEFAULT);
    }

    /**
     * Binds the writer to the client's batch transfer settings.
     *
     * @param session the owned serialized JDBC session
     * @param writeOptions the batch transfer and storage settings
     */
    public EntityWriter(JdbcSession session, WriteOptions writeOptions) {
        this.session = session;
        this.writeOptions = writeOptions;
        catalog = new PersistentCatalog(session);
    }

    /**
     * Inserts physical versions and constructs the official response before committing.
     *
     * @param request the official request and its explicitly supported options
     * @return the official response with input-ordered primary keys
     */
    public InsertResp insert(InsertReq request) {
        Checks.database(request.getDatabaseName());
        Checks.require(request != null && request.getClass() == InsertReq.class,
                "Custom InsertReq subclasses are unsupported");
        InsertReq defaults = InsertReq.builder().build();
        Checks.require(Objects.equals(request.getRlsPrincipal(), defaults.getRlsPrincipal()),
                "Unsupported parameter: rlsPrincipal");
        Checks.require(Objects.equals(request.getSkipRls(), defaults.getSkipRls()),
                "Unsupported parameter: skipRls");
        Checks.require(
                request.getData() != null && request.getData().size() <= 10000,
                "Insert requires a non-null batch of at most 10000 rows");
        if (request.getData().isEmpty()) {
            return session.run(
                    sql -> InsertResp.builder()
                            .InsertCnt(0)
                            .primaryKeys(Collections.emptyList())
                            .cost(0L)
                            .build());
        }
        return session.run(
                sql -> {
                    CollectionDefinition initial =
                            catalog.lockSharedAndRequireForWrite(sql, request.getCollectionName());
                    if (initial.bm25().isPresent()) {
                        catalog.lockRows(sql, initial);
                    } else {
                        catalog.lockForInsert(sql, initial);
                    }
                    CollectionDefinition collection = catalog.refreshLockedForWrite(
                            sql, request.getCollectionName(), initial);
                    boolean hasExplicitAutoId = hasExplicitAutoIdKeys(collection, request.getData());
                    List<List<Object>> values = encodeRows(collection, request.getData(), hasExplicitAutoId);
                    boolean shouldAllocateAutoId = collection.primary().isAutoId() && !hasExplicitAutoId;
                    if (shouldAllocateAutoId && isVarCharAutoId(collection)) {
                        checkVarCharAutoIdBatchCapacity(collection.primary().getMaxLength(), values.size());
                    }
                    String partition = PartitionScope.writeName(collection, request.getPartitionName());
                    if (shouldAllocateAutoId) {
                        injectAutoIds(sql, collection, values);
                    }
                    WriteBatch batch = new WriteBatch(
                            collection, values, hasExplicitAutoId || shouldAllocateAutoId, partition);
                    return insertBatch(sql, batch);
                });
    }

    static boolean isVarCharAutoId(CollectionDefinition collection) {
        return collection.primary().isAutoId() && collection.primary().getType() == DataType.VarChar;
    }

    static int textBatchSize(int columnsPerRow) {
        int safeColumns = Math.max(1, columnsPerRow);
        return Math.max(1, Math.min(MAX_TEXT_BATCH_ROWS, MAX_JDBC_PARAMETERS / safeColumns));
    }

    static long varCharAutoIdCapacity(int maxLength) {
        if (maxLength < 1 || maxLength > VARCHAR_BASE36_EXACT_MAX_LENGTH) {
            return -1L;
        }
        long capacity = 1L;
        for (int index = 0; index < maxLength; index++) {
            capacity *= 36L;
        }
        return capacity;
    }

    static String formatVarCharAutoId(long id, int maxLength) {
        Checks.require(maxLength >= 1, "Invalid VARCHAR primary key max_length");
        Checks.require(id >= 1L, "Invalid AutoID sequence value");
        String encoded = maxLength >= VARCHAR_DECIMAL_AUTO_ID_MIN_LENGTH
                ? Long.toString(id, 10)
                : Long.toString(id - 1L, 36);
        Checks.require(
                encoded.length() <= maxLength,
                "VARCHAR AutoID capacity exhausted for max_length " + maxLength);
        return encoded;
    }

    static void checkVarCharAutoIdBatchCapacity(int maxLength, int count) {
        long capacity = varCharAutoIdCapacity(maxLength);
        if (capacity > 0L && count > capacity) {
            Checks.require(false, "VARCHAR AutoID capacity exhausted for max_length " + maxLength);
        }
    }

    void injectAutoIds(SqlContext sql, CollectionDefinition collection, List<List<Object>> values)
            throws SQLException {
        int count = values.size();
        int maxLength = collection.primary().getMaxLength();
        if (isVarCharAutoId(collection)) {
            checkVarCharAutoIdBatchCapacity(maxLength, count);
        }
        List<Long> sequenceValues;
        try {
            sequenceValues = sql.query(
                    "SELECT nextval(?::regclass) FROM generate_series(1, ?) AS ordinal ORDER BY ordinal",
                    rows -> {
                        List<Long> ids = new ArrayList<>(count);
                        while (rows.next()) {
                            ids.add(rows.getLong(1));
                        }
                        return ids;
                    },
                    Arrays.asList(catalog.relation(collection.getTableName() + "_auto"), count));
        } catch (SQLException failure) {
            if ("2200H".equals(failure.getSQLState())) {
                throw OpenGaussMilvusException.builder(
                                ErrorCode.INVALID_PARAMS, "AutoID sequence capacity exhausted")
                        .sqlState("2200H")
                        .commitOutcome("rolled_back")
                        .stage(OpenGaussMilvusException.STAGE_EXECUTE)
                        .diagnostic("AutoID sequence capacity exhausted (SQLSTATE 2200H)")
                        .build();
            }
            throw failure;
        }
        Checks.require(sequenceValues.size() == count, "Unexpected AutoID count");
        int primaryPosition = primaryValuePosition(collection);
        for (int index = 0; index < count; index++) {
            Object generated = isVarCharAutoId(collection) ? formatVarCharAutoId(sequenceValues.get(index), maxLength)
                    : sequenceValues.get(index);
            values.get(index).add(primaryPosition, generated);
        }
    }

    private static int primaryValuePosition(CollectionDefinition collection) {
        int position = 0;
        for (FieldDefinition field : collection.storageFields()) {
            if (field.isPrimary()) {
                return position;
            }
            position += field.getType() == DataType.SparseFloatVector ? 2 : 1;
        }
        throw new IllegalStateException("Missing primary key");
    }

    private static boolean hasExplicitAutoIdKeys(CollectionDefinition collection, List<JsonObject> input) {
        if (!collection.primary().isAutoId()) {
            return false;
        }
        String primaryName = collection.primary().getName();
        int presentCount = 0;
        for (JsonObject entity : input) {
            if (entity != null && entity.has(primaryName)) {
                presentCount++;
            }
        }
        if (presentCount > 0 && presentCount < input.size()) {
            Checks.require(false, "Mixed explicit and omitted primary keys in batch");
        }
        if (presentCount == input.size()) {
            Checks.require(
                    collection.primary().getType() == DataType.VarChar,
                    "AutoID primary keys must be omitted");
            return true;
        }
        return false;
    }

    private InsertResp insertBatch(SqlContext sql, WriteBatch batch) throws SQLException {
        try (BinaryRows transfer = allocateBinary(sql, batch).orElse(null)) {
            batch.prepare(transfer);
            List<Object> keys = writeEncoded(sql, batch, transfer);
            return InsertResp.builder().InsertCnt(keys.size()).primaryKeys(keys).build();
        }
    }

    Optional<BinaryRows> allocateBinary(SqlContext sql, WriteBatch batch) throws SQLException {
        return BinaryRows.allocate(sql, writeOptions, batch.values,
                batch.collection.hasPartitionStorage() ? batch.partition : null);
    }

    List<Object> writeEncoded(SqlContext sql, WriteBatch batch, BinaryRows transfer) throws SQLException {
        CollectionDefinition collection = batch.collection;
        InsertCommand command = insertSql(collection, batch.hasPreservedAutoId);
        List<Object> keys;
        if (transfer == null) {
            keys = writeTextBatches(sql, collection, batch, command);
        } else {
            keys = copyRows(sql, collection, batch.values, command, transfer);
        }
        new Bm25Catalog(catalog).synchronize(sql, collection);
        return keys;
    }

    private List<Object> writeTextBatches(
            SqlContext sql, CollectionDefinition collection, WriteBatch batch, InsertCommand command)
            throws SQLException {
        List<Object> keys = new ArrayList<>(batch.values.size());
        int batchSize = textBatchSize(command.placeholders.size());
        for (int start = 0; start < batch.values.size(); start += batchSize) {
            int end = Math.min(batch.values.size(), start + batchSize);
            List<List<Object>> slice = batch.values.subList(start, end);
            if (slice.size() == 1) {
                keys.add(writeSingleTextRow(sql, batch, command, slice.get(0)));
            } else {
                writeMultiTextRows(sql, batch, command, slice, keys);
            }
        }
        return keys;
    }

    private Object writeSingleTextRow(
            SqlContext sql, WriteBatch batch, InsertCommand command, List<Object> row)
            throws SQLException {
        List<Object> bindings = new ArrayList<>(row);
        if (batch.collection.hasPartitionStorage()) {
            bindings.add(batch.partition);
        }
        return sql.query(command.singleRow(), rows -> {
            Checks.require(rows.next(), "Insert did not return a primary key");
            return EntityCodec.decode(batch.collection.primary(), rows, 1).orElse(null);
        }, bindings);
    }

    private void writeMultiTextRows(
            SqlContext sql,
            WriteBatch batch,
            InsertCommand command,
            List<List<Object>> slice,
            List<Object> keys)
            throws SQLException {
        List<Object> bindings = new ArrayList<>(slice.size() * command.placeholders.size());
        for (List<Object> row : slice) {
            bindings.addAll(row);
            if (batch.collection.hasPartitionStorage()) {
                bindings.add(batch.partition);
            }
        }
        List<OrderedKey> returned = sql.query(command.multiRow(slice.size()), rows -> {
            List<OrderedKey> items = new ArrayList<>(slice.size());
            while (rows.next()) {
                long rowId = rows.getLong(1);
                Object key = EntityCodec.decode(batch.collection.primary(), rows, 2).orElse(null);
                items.add(new OrderedKey(rowId, key));
            }
            return items;
        }, bindings);
        Checks.require(returned.size() == slice.size(), "Batch insert key count mismatch");
        returned.sort(Comparator.comparingLong(item -> item.rowId));
        List<Object> orderedKeys = new ArrayList<>(returned.size());
        for (OrderedKey item : returned) {
            orderedKeys.add(item.key);
        }
        verifyPrimaryKeyOrder(
                batch.collection, command, slice, orderedKeys,
                "Batch insert did not preserve input key order");
        keys.addAll(orderedKeys);
    }

    private List<Object> copyRows(SqlContext sql, CollectionDefinition collection,
            List<List<Object>> values, InsertCommand command, BinaryRows transfer) throws SQLException {
        String stage = "_og_mj_copy_" + UUID.randomUUID().toString().replace("-", "");
        List<String> definitions = new ArrayList<>();
        List<String> expressions = new ArrayList<>();
        for (int index = 0; index < command.placeholders.size(); index++) {
            String name = "c" + index;
            definitions.add(name + " TEXT");
            expressions.add(command.placeholders.get(index).replace("?", name));
        }
        sql.update("CREATE TEMP TABLE " + stage + " (ordinal BIGINT NOT NULL,"
                + String.join(",", definitions) + ") ON COMMIT PRESERVE ROWS");
        Checks.require(transfer.copy(sql, stage) == values.size(), "Binary write row count mismatch");
        List<Object> keys = sql.query(command.prefix + " SELECT " + String.join(",", expressions)
                + " FROM " + stage + " ORDER BY ordinal" + command.returning, rows -> {
                    List<Object> result = new ArrayList<>();
                    while (rows.next()) {
                        result.add(EntityCodec.decode(collection.primary(), rows, 1).orElse(null));
                    }
                    return result;
                });
        Checks.require(keys.size() == values.size(), "Binary insert key count mismatch");
        verifyPrimaryKeyOrder(
                collection, command, values, keys,
                "Binary insert did not preserve input key order");
        sql.update("DROP TABLE " + stage);
        return keys;
    }

    private static void verifyPrimaryKeyOrder(
            CollectionDefinition collection,
            InsertCommand command,
            List<List<Object>> rows,
            List<Object> keys,
            String failureMessage) {
        int primaryIndex = command.columns.indexOf(PersistentCatalog.quote(collection.primary().column()));
        if (primaryIndex >= 0 && command.placeholders.get(primaryIndex).startsWith("?")) {
            for (int index = 0; index < keys.size(); index++) {
                Checks.require(Objects.equals(rows.get(index).get(primaryIndex), keys.get(index)),
                        failureMessage);
            }
        }
    }

    List<List<Object>> encodeRows(
            CollectionDefinition collection, List<JsonObject> input, boolean hasPreservedAutoId) {
        Set<String> names = new HashSet<>();
        for (FieldDefinition field : collection.storageFields()) {
            if (!field.isAutoId() || hasPreservedAutoId) {
                names.add(field.getName());
            }
        }
        List<List<Object>> result = new ArrayList<>();
        for (JsonObject entity : input) {
            Checks.require(
                    entity == null
                            || !collection.bm25().isPresent()
                            || !entity.has(collection.bm25().get().getOutputName()),
                    "Function outputs must be omitted from writes");
            Checks.require(
                    entity != null
                            && (collection.hasDynamic() || names.containsAll(entity.keySet())),
                    "Rows may only contain declared non-AutoID fields");
            Checks.require(
                    !collection.primary().isAutoId()
                            || hasPreservedAutoId
                            || !entity.has(collection.primary().getName()),
                    "AutoID primary keys must be omitted");
            result.add(encodeRow(collection, entity, hasPreservedAutoId));
        }
        return result;
    }

    private List<Object> encodeRow(
            CollectionDefinition collection, JsonObject entity, boolean hasPreservedAutoId) {
        List<Object> values = new ArrayList<>();
        for (FieldDefinition field : collection.storageFields()) {
            if (!field.isAutoId() || hasPreservedAutoId) {
                JsonElement value = entity.get(field.getName());
                if (field.getType() == DataType.SparseFloatVector) {
                    SparseCodec.encodeColumns(field, value, values);
                } else {
                    values.add(EntityCodec.encode(field, value).orElse(null));
                }
                continue;
            }
        }
        if (collection.hasDynamic()) {
            JsonObject dynamic = new JsonObject();
            Set<String> declared = new HashSet<>();
            for (FieldDefinition field : collection.storageFields()) {
                declared.add(field.getName());
            }
            for (String name : entity.keySet()) {
                if (!declared.contains(name)) {
                    dynamic.add(name, entity.get(name));
                }
            }
            values.add(Checks.json(dynamic));
        }
        return values;
    }

    private InsertCommand insertSql(CollectionDefinition collection, boolean hasPreservedAutoId) {
        List<String> columns = new ArrayList<>();
        List<String> placeholders = new ArrayList<>();
        for (FieldDefinition field : collection.storageFields()) {
            if (field.isAutoId() && !hasPreservedAutoId) {
                continue;
            }
            columns.add(PersistentCatalog.quote(field.column()));
            if (field.getType() == DataType.JSON
                    || field.getType() == DataType.Array
                    || field.getType() == DataType.SparseFloatVector) {
                placeholders.add("?::jsonb");
            } else {
                placeholders.add("?::" + field.sqlType());
            }
            if (field.getType() == DataType.SparseFloatVector) {
                columns.add(PersistentCatalog.quote(field.searchColumn()));
                placeholders.add("?::" + field.searchSqlType());
            }
        }
        if (collection.hasDynamic()) {
            columns.add(PersistentCatalog.quote("_og_dynamic"));
            placeholders.add("?::jsonb");
        }
        if (collection.hasPartitionStorage()) {
            columns.add("\"_og_partition\"");
            placeholders.add("?::text");
        }
        String prefix = "INSERT INTO " + catalog.table(collection)
                + " (" + String.join(",", columns) + ")";
        return new InsertCommand(prefix, columns, placeholders,
                " RETURNING " + PersistentCatalog.quote(collection.primary().column()));
    }

    static final class WriteBatch {
        private final CollectionDefinition collection;
        private final List<List<Object>> values;
        private final boolean hasPreservedAutoId;
        private final String partition;

        WriteBatch(CollectionDefinition collection, List<List<Object>> values,
                boolean hasPreservedAutoId, String partition) {
            this.collection = collection;
            this.values = values;
            this.hasPreservedAutoId = hasPreservedAutoId;
            this.partition = partition;
        }

        void prepare(BinaryRows transfer) {
            if (transfer != null) {
                transfer.write(values);
            }
        }
    }

    private static final class InsertCommand {
        private final String prefix;
        private final List<String> columns;
        private final List<String> placeholders;
        private final String returning;

        private InsertCommand(String prefix, List<String> columns, List<String> placeholders,
                String returning) {
            this.prefix = prefix;
            this.columns = columns;
            this.placeholders = placeholders;
            this.returning = returning;
        }

        private String singleRow() {
            return prefix + " VALUES (" + String.join(",", placeholders) + ")" + returning;
        }

        private String multiRow(int rowCount) {
            int colCount = placeholders.size();
            List<String> aliases = new ArrayList<>(colCount + 1);
            List<String> projected = new ArrayList<>(colCount);
            aliases.add("ord");
            for (int col = 0; col < colCount; col++) {
                String alias = "c" + col;
                aliases.add(alias);
                projected.add("v." + alias);
            }
            String joinedPlaceholders = String.join(",", placeholders);
            StringBuilder sql = new StringBuilder(prefix)
                    .append(" SELECT ")
                    .append(String.join(",", projected))
                    .append(" FROM (VALUES ");
            for (int row = 0; row < rowCount; row++) {
                if (row > 0) {
                    sql.append(',');
                }
                sql.append('(').append(row).append(',').append(joinedPlaceholders).append(')');
            }
            String pkColumn = returning.substring(" RETURNING ".length());
            return sql.append(") AS v(")
                    .append(String.join(",", aliases))
                    .append(") ORDER BY v.ord RETURNING \"_og_row_id\", ")
                    .append(pkColumn)
                    .toString();
        }
    }

    private static final class OrderedKey {
        private final long rowId;
        private final Object key;

        private OrderedKey(long rowId, Object key) {
            this.rowId = rowId;
            this.key = key;
        }
    }
}
