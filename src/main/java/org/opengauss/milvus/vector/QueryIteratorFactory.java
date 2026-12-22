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

import io.milvus.response.QueryResultsWrapper;
import io.milvus.v2.service.vector.request.QueryIteratorReq;

import org.opengauss.milvus.connection.CursorLease;
import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.iterator.IteratorRegistry;
import org.opengauss.milvus.iterator.OpenGaussQueryIterator;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.partition.PartitionScope;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;

import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Freezes validated namespace, fields and data view before returning an independent SQL cursor.
 *
 * @since 0.1.0
 */
public final class QueryIteratorFactory {
    private final JdbcSession session;
    private final PersistentCatalog catalog;
    private final IteratorRegistry registry;

    /**
     * Uses the same physical connection source while borrowing a distinct iterator lease.
     *
     * @param session the primary client's serialized metadata session
     * @param registry the client's bounded resource registry
     */
    public QueryIteratorFactory(JdbcSession session, IteratorRegistry registry) {
        this.session = session;
        this.catalog = new PersistentCatalog(session);
        this.registry = registry;
    }

    /**
     * Validates the official request and returns a real server-backed iterator.
     *
     * @param request the official iterator request
     * @return the separately owned iterator
     */
    public OpenGaussQueryIterator open(QueryIteratorReq request) {
        validate(request);
        return registry.open(registration -> session.runBounded(sql -> {
            ReadPlan plan = plan(sql, request);
            int batchSize = (int) request.getBatchSize();
            if (request.getLimit() != -1) {
                catalog.lockStorageForRead(sql, plan.collection);
                List<QueryResultsWrapper.RowRecord> rows = snapshot(sql, plan);
                return new OpenGaussQueryIterator(rows, batchSize, registration);
            }
            CursorLease lease = session.openCursor(registration);
            lease.declare(plan.command, plan.parameters, cursorSql -> {
                catalog.lockStorageForRead(cursorSql, plan.collection);
                return null;
            });
            return new OpenGaussQueryIterator(lease, plan.projection, batchSize, registration);
        }));
    }

    private List<QueryResultsWrapper.RowRecord> snapshot(SqlContext sql, ReadPlan plan)
            throws SQLException {
        List<QueryResultsWrapper.RowRecord> snapshot = new ArrayList<>();
        sql.scan(plan.command, plan.parameters, plan.projection.wirePageSize(0), rows -> {
            int count = 0;
            while (rows.next()) {
                sql.checkBudget();
                Map<String, Object> fields = plan.projection.decode(rows, 1);
                snapshot.add(Projection.rowRecord(fields));
                count++;
            }
            return count;
        });
        return snapshot;
    }

    ReadPlan plan(SqlContext sql, QueryIteratorReq request) throws SQLException {
        CollectionDefinition collection =
                catalog.requireForRead(sql, request.getCollectionName());
        PartitionScope scope =
                PartitionScope.reads(sql, catalog, collection, request.getPartitionNames());
        org.opengauss.milvus.expression.SqlFilter filter =
                org.opengauss.milvus.expression.FilterCompiler.compile(
                        collection, request.getExpr(), request.getFilterTemplateValues());
        List<Object> parameters = new ArrayList<>(scope.parameters());
        parameters.addAll(filter.parameters());
        Checks.require(parameters.size() + 2 <= EntityWriter.MAX_JDBC_PARAMETERS, "Iterator binding budget exceeded");
        parameters.add(request.getLimit());
        parameters.add(request.getOffset());
        String predicate = RowSelection.visible(collection) + " AND (" + scope.predicate() + ")";
        Projection projection = Projection.of(collection, request.getOutputFields(), true);
        String command = RowSelection.latest(catalog, collection, predicate, filter.sql(), projection);
        return new ReadPlan(collection, command, parameters, projection);
    }

    static final class ReadPlan {
        private final CollectionDefinition collection;
        private final String command;
        private final List<Object> parameters;
        private final Projection projection;

        private ReadPlan(CollectionDefinition collection, String command,
                List<Object> parameters, Projection projection) {
            this.collection = collection;
            this.command = command;
            this.parameters = parameters;
            this.projection = projection;
        }

        String command() {
            return command;
        }

        List<Object> parameters() {
            return Collections.unmodifiableList(parameters);
        }
    }

    private static void validate(QueryIteratorReq request) {
        Checks.require(request != null, "Query iterator request is required");
        Checks.name(request.getCollectionName());
        Checks.require(request != null && request.getClass() == QueryIteratorReq.class,
                "Custom QueryIteratorReq subclasses are unsupported");
        QueryIteratorReq defaults = QueryIteratorReq.builder().build();
        Checks.require(Objects.equals(request.getClusterId(), defaults.getClusterId()),
                "Unsupported parameter: clusterId");
        Checks.require(Objects.equals(request.isIgnoreGrowing(), defaults.isIgnoreGrowing()),
                "Unsupported parameter: ignoreGrowing");
        Checks.require(Objects.equals(request.getTimezone(), defaults.getTimezone()),
                "Unsupported parameter: timezone");
        Checks.require(Objects.equals(request.isReduceStopForBest(), defaults.isReduceStopForBest()),
                "Unsupported parameter: reduceStopForBest");
        Checks.require(Objects.equals(request.getRlsPrincipal(), defaults.getRlsPrincipal()),
                "Unsupported parameter: rlsPrincipal");
        Checks.require(Objects.equals(request.getSkipRls(), defaults.getSkipRls()),
                "Unsupported parameter: skipRls");
        Checks.require(Objects.equals(request.getCursor(), defaults.getCursor()),
                "Unsupported parameter: cursor");
        Checks.database(request.getDatabaseName());
        Checks.require(
                request.getBatchSize() >= 1 && request.getBatchSize() <= 16384,
                "Iterator batchSize requires 1..16384");
        Checks.require(
                request.getLimit() == -1 || (request.getLimit() > 0 && request.getLimit() <= 16384),
                "Iterator limit requires -1 or 1..16384");
        Checks.require(
                request.getOffset() >= 0 && request.getOffset() <= 16384,
                "Iterator offset requires 0..16384");
    }
}
