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

import io.milvus.v2.service.vector.request.DeleteReq;
import io.milvus.v2.service.vector.response.DeleteResp;

import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.expression.FilterCompiler;
import org.opengauss.milvus.expression.SqlFilter;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;

import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.OptionalLong;

/**
 * Retires every version of selected logical keys within one serialized transaction.
 *
 * @since 0.1.0
 */
public final class EntityDeleter {
    private final JdbcSession session;
    private final PersistentCatalog catalog;

    /**
     * Binds deletion to its client's connection and persistent catalog.
     *
     * @param session the client's owned transaction session
     */
    public EntityDeleter(JdbcSession session) {
        this.session = session;
        catalog = new PersistentCatalog(session);
    }

    /**
     * Deletes bound IDs or keys selected by a supported expression.
     *
     * @param request the official request with one explicit selection
     * @return the official logical deletion count, without echoed keys
     */
    public DeleteResp delete(DeleteReq request) {
        validate(request);
        return session.run(sql -> execute(sql, request));
    }

    private DeleteResp execute(SqlContext sql, DeleteReq request) throws SQLException {
        CollectionDefinition initial =
                catalog.lockSharedAndRequireForWrite(sql, request.getCollectionName());
        catalog.lockRows(sql, initial);
        CollectionDefinition collection = catalog.refreshLockedForWrite(
                sql, request.getCollectionName(), initial);
        Selection selection = selection(collection, request);
        long count =
                selection.directCount.isPresent()
                        ? selection.directCount.getAsLong()
                        : matchedCount(sql, collection, selection);
        retire(sql, collection, selection);
        if (count > 0) {
            new org.opengauss.milvus.function.Bm25Catalog(catalog).synchronize(sql, collection);
        }
        return DeleteResp.builder()
                .deleteCnt(count)
                .primaryKeys(Collections.emptyList())
                .cost(0L)
                .build();
    }

    private void retire(SqlContext sql, CollectionDefinition writable, Selection selection)
            throws SQLException {
        String key = PersistentCatalog.quote(writable.primary().column());
        String predicate = "(" + selection.retirement.predicate() + ") AND "
                + key + " IN (SELECT " + key + candidates(writable, selection) + ")";
        List<Object> bindings = new ArrayList<>(selection.retirement.parameters());
        bindings.addAll(selection.values);
        RowSelection.retire(sql, catalog, writable, predicate, bindings);
    }

    private String candidates(CollectionDefinition writable, Selection selection) {
        return " FROM "
                + catalog.table(writable)
                + " WHERE "
                + RowSelection.visible(writable)
                + " AND ("
                + selection.sql
                + ")";
    }

    private long matchedCount(SqlContext sql, CollectionDefinition collection, Selection selection)
            throws SQLException {
        return sql.query(
                "SELECT count(DISTINCT "
                        + PersistentCatalog.quote(collection.primary().column())
                        + ")"
                        + candidates(collection, selection),
                rows -> {
                    rows.next();
                    return rows.getLong(1);
                },
                selection.values);
    }

    private Selection selection(CollectionDefinition collection, DeleteReq request) {
        org.opengauss.milvus.partition.PartitionScope retirement =
                org.opengauss.milvus.partition.PartitionScope.mutation(
                        collection, request.getPartitionName());
        if (request.getIds() != null) {
            List<Object> values = new ArrayList<>();
            String predicate =
                    RowSelection.predicate(collection.primary(), request.getIds(), values);
            long count = new HashSet<>(values).size();
            values.addAll(retirement.parameters());
            return new Selection(
                    "(" + predicate + ") AND (" + retirement.predicate() + ")",
                    values,
                    OptionalLong.of(count),
                    retirement);
        }
        SqlFilter compiled =
                FilterCompiler.compile(
                        collection, request.getFilter(), request.getFilterTemplateValues());
        List<Object> values = new ArrayList<>(compiled.parameters());
        values.addAll(retirement.parameters());
        return new Selection(
                "(" + compiled.sql() + ") AND (" + retirement.predicate() + ")",
                values,
                compiled.directKeyCount(),
                retirement);
    }

    private void validate(DeleteReq request) {
        Checks.database(request.getDatabaseName());
        Checks.require(request != null && request.getClass() == DeleteReq.class,
                "Custom DeleteReq subclasses are unsupported");
        DeleteReq defaults = DeleteReq.builder().collectionName(request.getCollectionName()).build();
        Checks.require(Objects.equals(request.getRlsPrincipal(), defaults.getRlsPrincipal()),
                "Unsupported parameter: rlsPrincipal");
        Checks.require(Objects.equals(request.getSkipRls(), defaults.getSkipRls()),
                "Unsupported parameter: skipRls");
        Checks.require(
                request.getIds() == null || request.getFilter() == null,
                "filter and ids cannot both be set");
        if (request.getIds() != null) {
            Checks.require(!request.getIds().isEmpty(), "Delete IDs cannot be empty");
            Checks.require(
                    request.getFilterTemplateValues() == null
                            || request.getFilterTemplateValues().isEmpty(),
                    "ID deletion does not accept filter templates");
        } else {
            Checks.require(
                    request.getFilter() != null && !request.getFilter().trim().isEmpty(),
                    "Deletion requires explicit IDs or a nonempty filter");
        }
    }

    /**
     * Clears physical versions while preserving collection, indexes and sequence state.
     *
     * @param name the managed logical collection name
     */
    public void truncate(String name) {
        Checks.name(name);
        session.run(
                sql -> {
                    CollectionDefinition initial =
                            catalog.lockSharedAndRequireForUpdate(sql, name);
                    catalog.lockStorageForDdl(sql, initial);
                    CollectionDefinition collection =
                            catalog.refreshLockedForWrite(sql, name, initial);
                    sql.update("DELETE FROM " + catalog.table(collection));
                    new org.opengauss.milvus.function.Bm25Catalog(catalog)
                            .synchronize(sql, collection);
                    return null;
                });
    }

    private static final class Selection {
        private final String sql;
        private final List<Object> values;
        private final OptionalLong directCount;
        private final org.opengauss.milvus.partition.PartitionScope retirement;

        private Selection(
                String predicate,
                List<Object> bindings,
                OptionalLong count,
                org.opengauss.milvus.partition.PartitionScope retirement) {
            sql = predicate;
            values = bindings;
            directCount = count;
            this.retirement = retirement;
        }
    }
}
