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

import io.milvus.common.utils.JsonUtils;
import io.milvus.v2.common.DataType;

import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.FieldDefinition;

import java.math.BigDecimal;
import java.sql.SQLException;
import java.util.Collections;
import java.util.List;

/**
 * Bound logical keys and physical visibility shared by readers and writers.
 *
 * @since 0.1.0
 */
final class RowSelection {
    static final int MAX_LOGICAL_BINDINGS = 10000;
    static final int INTERNAL_PARTITION_BINDING_RESERVE = 2;
    static final int MAX_RETIREMENT_PARAMETERS =
            MAX_LOGICAL_BINDINGS + INTERNAL_PARTITION_BINDING_RESERVE;

    private RowSelection() {}

    static String latest(
            PersistentCatalog catalog, CollectionDefinition collection,
            String predicate, String filter, Projection projection) {
        String key = PersistentCatalog.quote(collection.primary().column());
        return "SELECT " + projection.columns()
                + " FROM (SELECT storage.*, row_number() OVER (PARTITION BY " + key
                + " ORDER BY \"_og_row_id\" DESC) AS \"__version_rank\" FROM "
                + catalog.table(collection) + " storage WHERE " + predicate
                + " AND (" + filter + ")) latest WHERE \"__version_rank\"=1"
                + " ORDER BY " + key + " LIMIT NULLIF(?,-1) OFFSET ?";
    }

    static String visible(CollectionDefinition collection) {
        return "NOT \"_og_deleted\"";
    }

    static void retire(SqlContext sql, PersistentCatalog catalog, CollectionDefinition collection,
            String predicate, List<Object> parameters) throws SQLException {
        Checks.require(
                parameters.size() <= MAX_RETIREMENT_PARAMETERS,
                "Retirement binding budget exceeded");
        sql.update("UPDATE " + catalog.table(collection) + " SET \"_og_deleted\"=TRUE WHERE "
                + visible(collection) + " AND (" + predicate + ")", parameters);
    }

    static String predicate(FieldDefinition primary, List<Object> ids, List<Object> parameters) {
        if (ids == null) {
            return "TRUE";
        }
        Checks.require(ids.size() <= MAX_LOGICAL_BINDINGS, "IDs exceed the query binding budget");
        if (ids.isEmpty()) {
            return "FALSE";
        }
        for (Object id : ids) {
            parameters.add(primaryValue(primary, id));
        }
        String column = PersistentCatalog.quote(primary.column());
        if (primary.getType() == DataType.VarChar && ids.size() <= 1000) {
            parameters.addAll(ids);
            return "(pg_catalog.md5(" + column + ") IN ("
                    + String.join(",", Collections.nCopies(ids.size(), "pg_catalog.md5(?::text)"))
                    + ") AND " + column + " IN (" + String.join(",", Collections.nCopies(ids.size(), "?")) + "))";
        }
        return column
                + " IN ("
                + String.join(",", Collections.nCopies(ids.size(), "?"))
                + ")";
    }

    static Object primaryValue(FieldDefinition primary, Object id) {
        if (primary.getType() == DataType.VarChar) {
            Checks.require(id instanceof String, "VarChar IDs require strings");
            return EntityCodec.encode(primary, JsonUtils.toJsonTree(id)).orElse(null);
        }
        Checks.require(id instanceof Number, "Int64 IDs require integral numbers");
        try {
            return new BigDecimal(id.toString()).longValueExact();
        } catch (NumberFormatException | ArithmeticException failure) {
            Checks.require(false, "Int64 ID is fractional or outside range");
            throw new IllegalStateException("Invalid ID");
        }
    }
}
