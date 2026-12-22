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

package org.opengauss.milvus.index;

import org.opengauss.milvus.connection.SqlContext;

import java.sql.ResultSet;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Catalog facts shared by ownership, physical definition and competing ANN checks on one relation.
 *
 * @since 0.1.0
 */
public final class IndexFacts {
    private final List<Entry> entries;

    private IndexFacts(List<Entry> entries) {
        this.entries = entries;
    }

    /**
     * Reads each index attached to the relation whose OID was verified under lock.
     *
     * @param sql the transaction executor
     * @param identity the verified relation OID
     * @return the transaction-local index facts
     * @throws SQLException when the catalog cannot be read
     */
    public static IndexFacts read(SqlContext sql, long identity) throws SQLException {
        return read(sql, "?::bigint::oid", "", Collections.singletonList(identity));
    }

    static IndexFacts forVerification(
            SqlContext sql, String relation, String name, String column, String opclass)
            throws SQLException {
        return read(sql, "?::regclass", " AND (c.relname=? OR ("
                        + "COALESCE(f.attname,pg_catalog.pg_get_expr(i.indexprs,i.indrelid))=? AND o.opcname=?"
                        + " AND a.amname IN ('hnsw','ivfflat') AND i.indisvalid))",
                Arrays.asList(relation, name, column, opclass));
    }

    private static IndexFacts read(
            SqlContext sql, String relationParameter, String suffix, List<?> parameters)
            throws SQLException {
        return sql.query(
                "SELECT i.indexrelid::bigint,c.relname,obj_description(c.oid,'pg_class'),a.amname,"
                        + " COALESCE(f.attname,pg_catalog.pg_get_expr(i.indexprs,i.indrelid)),o.opcname,"
                        + " i.indnatts,i.indisvalid,c.reloptions::text,"
                        + " (i.indpred IS NULL)"
                        + " FROM pg_catalog.pg_index i LEFT JOIN pg_catalog.pg_class c ON"
                        + " c.oid=i.indexrelid LEFT JOIN pg_catalog.pg_am a ON a.oid=c.relam"
                        + " LEFT JOIN pg_catalog.pg_attribute f ON f.attrelid=i.indrelid"
                        + " AND f.attnum=i.indkey[0] LEFT JOIN pg_catalog.pg_opclass o ON"
                        + " o.oid=i.indclass[0] WHERE i.indrelid=" + relationParameter + suffix,
                rows -> {
                    List<Entry> facts = new ArrayList<>();
                    while (rows.next()) {
                        facts.add(new Entry(rows));
                    }
                    return new IndexFacts(facts);
                },
                parameters);
    }

    java.util.Optional<Entry> named(String name) {
        for (Entry entry : entries) {
            if (name.equals(entry.name) && entry.method != null
                    && entry.column != null && entry.opclass != null) {
                return java.util.Optional.of(entry);
            }
        }
        return java.util.Optional.empty();
    }

    boolean hasCompetitor(String column, String opclass, long identity) {
        return entries.stream().anyMatch(entry -> entry.oid != identity && entry.isValid
                && column.equals(entry.column) && opclass.equals(entry.opclass)
                && ("hnsw".equals(entry.method) || "ivfflat".equals(entry.method)));
    }

    static final class Entry {
        final long oid;
        final String name;
        final String marker;
        final String method;
        final String column;
        final String opclass;
        final int columns;
        final boolean isValid;
        final String options;
        final boolean isUnconditional;

        private Entry(ResultSet row) throws SQLException {
            oid = row.getLong(1);
            name = row.getString(2);
            marker = row.getString(3);
            method = row.getString(4);
            column = row.getString(5);
            opclass = row.getString(6);
            columns = row.getInt(7);
            isValid = row.getBoolean(8);
            options = row.getString(9);
            isUnconditional = row.getBoolean(10);
        }
    }
}
