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

import io.milvus.response.QueryResultsWrapper.RowRecord;

import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.FieldDefinition;

import java.sql.ResultSet;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Declared-field projection shared by query and exact search.
 *
 * @since 0.1.0
 */
public final class Projection {
    private final List<FieldDefinition> fields;
    private final Set<String> dynamicNames;
    private final boolean hasAllDynamic;
    private final boolean isQuery;

    private Projection(
            List<FieldDefinition> fields,
            Set<String> dynamicNames,
            boolean hasAllDynamic,
            boolean isQuery) {
        this.fields = fields;
        this.dynamicNames = dynamicNames;
        this.hasAllDynamic = hasAllDynamic;
        this.isQuery = isQuery;
    }

    /**
     * Validates output names and optionally includes the query primary key.
     *
     * @param collection the validated persistent collection definition
     * @param names the requested declared output fields
     * @param hasPrimary whether projection must include the primary key
     * @return the validated declared-field projection
     */
    public static Projection of(
            CollectionDefinition collection, List<String> names, boolean hasPrimary) {
        Set<String> selected = new LinkedHashSet<>();
        if (hasPrimary) {
            selected.add(collection.primary().getName());
        }
        if (names != null) {
            for (String name : names) {
                select(collection, selected, name);
            }
        }
        List<FieldDefinition> fields = new ArrayList<>();
        Set<String> dynamic = new LinkedHashSet<>();
        for (String name : selected) {
            if (name.equals("$meta")) {
                continue;
            }
            java.util.Optional<FieldDefinition> declared =
                    collection.fields().stream()
                            .filter(field -> field.getName().equals(name))
                            .findFirst();
            if (declared.isPresent()) {
                Checks.require(
                        !declared.get().isFunctionOutput(),
                        "Generated function outputs cannot be projected");
                fields.add(declared.get());
            } else {
                Checks.require(collection.hasDynamic(), "Unknown declared field");
                Checks.fieldReference(name);
                dynamic.add(name);
            }
        }
        return new Projection(fields, dynamic, selected.contains("$meta"), hasPrimary);
    }

    private static void select(CollectionDefinition collection, Set<String> selected, String name) {
        Checks.require(name != null, "Output field name is required");
        if (!name.equals("*")) {
            Checks.require(
                    !name.equals("$meta") || collection.hasDynamic(),
                    "Dynamic fields are disabled");
            selected.add(name);
            return;
        }
        for (FieldDefinition field : collection.storageFields()) {
            selected.add(field.getName());
        }
        if (collection.hasDynamic()) {
            selected.add("$meta");
        }
    }

    /**
     * Returns only quoted internal columns, never user SQL expressions.
     *
     * @return only quoted internal columns, never user SQL expressions
     */
    public String columns() {
        List<String> columns = new ArrayList<>();
        for (FieldDefinition field : fields) {
            columns.add(PersistentCatalog.quote(field.column()));
        }
        if (hasAllDynamic || !dynamicNames.isEmpty()) {
            columns.add(PersistentCatalog.quote("_og_dynamic"));
        }
        return String.join(",", columns);
    }

    /**
     * Decodes one entity from a known consecutive result-column range.
     *
     * @param rows the JDBC query result set
     * @param offset the one-based start column of projected fields
     * @return the decoded result described above
     * @throws SQLException if the underlying operation cannot complete
     */
    public Map<String, Object> decode(ResultSet rows, int offset) throws SQLException {
        Map<String, Object> entity = decodeFields(rows, offset);
        if (hasAllDynamic || !dynamicNames.isEmpty()) {
            com.google.gson.JsonObject dynamic = readDynamic(rows, offset);
            if (hasAllDynamic && !isQuery) {
                entity.put("$meta", dynamic);
            } else {
                mergeDynamic(entity, dynamic);
            }
        }
        return entity;
    }

    /**
     * Adapts decoded projection fields to the official iterator row type.
     *
     * @param fields the decoded entity fields
     * @return the row record in projection order
     */
    public static RowRecord rowRecord(Map<String, Object> fields) {
        RowRecord record = new RowRecord();
        fields.forEach(record::put);
        return record;
    }

    int wirePageSize(long fixedBytes) {
        long rowBytes = 32 + fixedBytes;
        for (FieldDefinition field : fields) {
            rowBytes += wireFieldBytes(field);
        }
        if (hasAllDynamic || !dynamicNames.isEmpty()) {
            // FETCH sizing hint only; it does not bound the combined result payload.
            rowBytes += 4096L;
        }
        return (int) Math.max(1, Math.min(64, (16L * 1024 * 1024) / rowBytes));
    }

    static long wireFieldBytes(FieldDefinition field) {
        switch (field.getType()) {
            case VarChar:
                // SQL VARCHAR length counts characters, which may each take four UTF-8 bytes.
                return 4L * field.getMaxLength() + 4;
            case JSON:
            case Array:
                // Estimated wire size for paging, not a value size limit.
                return 4096L;
            case SparseFloatVector:
                // Include explicit zeros kept in the logical JSONB column.
                return SparseCodec.MAX_PROJECTED_BYTES;
            case FloatVector:
            case Float16Vector:
            case BFloat16Vector:
                return 32L * field.getDimension() + 4;
            case BinaryVector:
                return field.getDimension() + 4L;
            default:
                return 32;
        }
    }

    Map<String, Object> decodeFields(ResultSet rows, int offset) throws SQLException {
        Map<String, Object> entity = new LinkedHashMap<>();
        for (int index = 0; index < fields.size(); index++) {
            entity.put(fields.get(index).getName(),
                    EntityCodec.decode(fields.get(index), rows, offset + index).orElse(null));
        }
        return entity;
    }

    com.google.gson.JsonObject readDynamic(ResultSet rows, int offset) throws SQLException {
        return com.google.gson.JsonParser.parseString(rows.getString(offset + fields.size()))
                .getAsJsonObject();
    }

    private void mergeDynamic(Map<String, Object> entity, com.google.gson.JsonObject dynamic) {
        for (String name : dynamic.keySet()) {
            if ((hasAllDynamic || dynamicNames.contains(name)) && !entity.containsKey(name)) {
                entity.put(
                        name,
                        io.milvus.response.FieldDataWrapper.ValueOfJSONElement(dynamic.get(name)));
            }
        }
    }
}
