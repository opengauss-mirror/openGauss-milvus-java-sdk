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

package org.opengauss.milvus.collection;

import io.milvus.v2.service.collection.request.AddCollectionFieldReq;
import io.milvus.v2.service.collection.request.AlterCollectionFieldReq;
import io.milvus.v2.service.collection.request.DropCollectionFieldReq;

import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.FieldDefinition;
import org.opengauss.milvus.vector.EntityCodec;

import java.sql.SQLException;
import java.util.Arrays;
import java.util.Collections;
import java.util.Map;
import java.util.Objects;

/**
 * Evolves scalar storage, backfill and schema metadata in one serialized transaction.
 *
 * @since 0.1.0
 */
public final class FieldAlter {
    private final JdbcSession session;
    private final PersistentCatalog catalog;

    /**
     * Uses the route already frozen by the public client.
     *
     * @param session the serialized transaction owner
     */
    public FieldAlter(JdbcSession session) {
        this.session = session;
        catalog = new PersistentCatalog(session);
    }

    /**
     * Adds a bounded scalar field and materializes its default in every physical version.
     *
     * @param request the official field declaration and namespace
     */
    public void add(AddCollectionFieldReq request) {
        Checks.name(request.getCollectionName());
        Checks.require(request.getDataType() != null, "Field type is required");
        Checks.require(request.getClass() == AddCollectionFieldReq.class,
                "Custom AddCollectionFieldReq subclasses are unsupported");
        checkAddOptions(request);
        io.milvus.v2.service.collection.request.CreateCollectionReq.FieldSchema declaration =
                io.milvus.v2.utils.SchemaUtils.convertFieldReqToFieldSchema(request);
        session.run(
                sql -> {
                    CollectionDefinition original =
                            catalog.lockSharedAndRequireForUpdate(sql, request.getCollectionName());
                    CollectionDefinition updated = original.withAddedField(declaration);
                    FieldDefinition field = updated.field(request.getFieldName());
                    catalog.lockStorageForDdl(sql, original);
                    checkDynamicCollision(sql, original, field.getName());
                    addStorage(sql, original, field);
                    catalog.replace(sql, updated);
                    return Boolean.TRUE;
                });
    }

    private static void checkAddOptions(AddCollectionFieldReq request) {
        AddCollectionFieldReq defaults = AddCollectionFieldReq.builder().build();
        Checks.require(Objects.equals(request.getIsPartitionKey(), defaults.getIsPartitionKey()),
                "Unsupported add-field parameter: isPartitionKey");
        Checks.require(Objects.equals(request.getIsClusteringKey(), defaults.getIsClusteringKey()),
                "Unsupported add-field parameter: isClusteringKey");
        Checks.require(Objects.equals(request.getEnableAnalyzer(), defaults.getEnableAnalyzer()),
                "Unsupported add-field parameter: enableAnalyzer");
        Checks.require(Objects.equals(request.getAnalyzerParams(), defaults.getAnalyzerParams()),
                "Unsupported add-field parameter: analyzerParams");
        Checks.require(Objects.equals(request.getEnableMatch(), defaults.getEnableMatch()),
                "Unsupported add-field parameter: enableMatch");
        Checks.require(Objects.equals(request.getTypeParams(), defaults.getTypeParams()),
                "Unsupported add-field parameter: typeParams");
        Checks.require(Objects.equals(request.getMultiAnalyzerParams(), defaults.getMultiAnalyzerParams()),
                "Unsupported add-field parameter: multiAnalyzerParams");
        Checks.require(Objects.equals(request.getExternalField(), defaults.getExternalField()),
                "Unsupported add-field parameter: externalField");
        Checks.require(Objects.equals(request.getStructFields(), defaults.getStructFields()),
                "Unsupported add-field parameter: structFields");
    }

    private void checkDynamicCollision(SqlContext sql, CollectionDefinition collection, String name)
            throws SQLException {
        if (collection.hasDynamic()) {
            boolean hasValue =
                    sql.query(
                            "SELECT EXISTS(SELECT 1 FROM "
                                    + catalog.table(collection)
                                    + " WHERE \"__dynamic\" -> ? IS NOT NULL)",
                            rows -> {
                                rows.next();
                                return rows.getBoolean(1);
                            },
                            Collections.singletonList(name));
            Checks.require(!hasValue, "Existing dynamic keys cannot be shadowed by an added field");
        }
    }

    private void addStorage(SqlContext sql, CollectionDefinition collection, FieldDefinition field)
            throws SQLException {
        String column = PersistentCatalog.quote(field.column());
        sql.update(
                "ALTER TABLE "
                        + catalog.table(collection)
                        + " ADD COLUMN "
                        + column
                        + " "
                        + field.sqlType());
        java.util.Optional<Object> value = EntityCodec.encode(field, null);
        if (value.isPresent()) {
            sql.update(
                    "UPDATE "
                            + catalog.table(collection)
                            + " SET "
                            + column
                            + "=CAST(? AS "
                            + field.sqlType()
                            + ")",
                    Collections.singletonList(value.get()));
        }
        if (!field.isNullable()) {
            sql.update(
                    "ALTER TABLE "
                            + catalog.table(collection)
                            + " ALTER COLUMN "
                            + column
                            + " SET NOT NULL");
        }
    }

    /**
     * Widens a VARCHAR byte limit while protecting unsupported field properties.
     *
     * @param request the official field properties request
     */
    public void alter(AlterCollectionFieldReq request) {
        Checks.name(request.getCollectionName());
        Checks.fieldReference(request.getFieldName());
        Map<String, String> properties = request.getProperties();
        Checks.require(
                properties != null
                        && properties.size() == 1
                        && properties.containsKey("max_length"),
                "Only max_length VARCHAR widening is supported");
        int length = parseLength(properties.get("max_length"));
        session.run(
                sql -> {
                    CollectionDefinition original =
                            catalog.lockSharedAndRequireForUpdate(sql, request.getCollectionName());
                    CollectionDefinition updated =
                            original.withMaxLength(request.getFieldName(), length);
                    FieldDefinition field = updated.field(request.getFieldName());
                    catalog.lockStorageForDdl(sql, original);
                    sql.update(
                            "ALTER TABLE "
                                    + catalog.table(original)
                                    + " ALTER COLUMN "
                                    + PersistentCatalog.quote(field.column())
                                    + " TYPE "
                                    + field.sqlType());
                    catalog.replace(sql, updated);
                    return Boolean.TRUE;
                });
    }

    private int parseLength(String value) {
        Checks.require(value != null && value.matches("[0-9]{1,5}"), "max_length must be 1..65535");
        int length = Integer.parseInt(value);
        Checks.require(length >= 1 && length <= 65535, "max_length must be 1..65535");
        return length;
    }

    /**
     * Removes exactly one scalar field selected by name or stable field ID.
     *
     * @param request the official field removal request
     */
    public void drop(DropCollectionFieldReq request) {
        Checks.name(request.getCollectionName());
        boolean hasName = request.getFieldName() != null && !request.getFieldName().isEmpty();
        Checks.require(
                hasName != (request.getFieldId() != null),
                "Specify exactly one fieldName or fieldId");
        if (hasName) {
            Checks.fieldReference(request.getFieldName());
        }
        session.run(
                sql -> {
                    CollectionDefinition original =
                            catalog.lockSharedAndRequireForUpdate(sql, request.getCollectionName());
                    FieldDefinition field =
                            hasName
                                    ? original.field(request.getFieldName())
                                    : fieldById(original, request.getFieldId());
                    CollectionDefinition updated = original.withRemovedField(field);
                    catalog.lockStorageForDdl(sql, original);
                    checkDependencies(sql, original, field);
                    sql.update(
                            "ALTER TABLE "
                                    + catalog.table(original)
                                    + " DROP COLUMN "
                                    + PersistentCatalog.quote(field.column())
                                    + " RESTRICT");
                    catalog.replace(sql, updated);
                    return Boolean.TRUE;
                });
    }

    private void checkDependencies(
            SqlContext sql, CollectionDefinition collection, FieldDefinition field)
            throws SQLException {
        boolean hasDependency =
                sql.query(
                        "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_depend d JOIN"
                            + " pg_catalog.pg_attribute a ON a.attrelid=d.refobjid AND"
                            + " a.attnum=d.refobjsubid WHERE"
                            + " d.refclassid='pg_catalog.pg_class'::regclass AND"
                            + " d.refobjid=?::regclass AND a.attname=? AND d.deptype IN ('n','a'))",
                        rows -> {
                            rows.next();
                            return rows.getBoolean(1);
                        },
                        Arrays.asList(catalog.table(collection), field.column()));
        Checks.require(!hasDependency, "External indexes or dependencies protect this field");
    }

    private FieldDefinition fieldById(CollectionDefinition collection, Long id) {
        for (FieldDefinition field : collection.fields()) {
            if (Long.valueOf(field.getFieldId()).equals(id)) {
                return field;
            }
        }
        Checks.require(false, "Field does not exist");
        throw new IllegalStateException("Missing field");
    }
}
