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

import io.milvus.v2.service.vector.VectorService;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.response.GetResp;
import io.milvus.v2.service.vector.response.QueryResp;

import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.expression.FilterCompiler;
import org.opengauss.milvus.expression.SqlFilter;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.ReadRequestChecks;

import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Bound primary-key reads and bounded basic query over persistent physical versions.
 *
 * @since 0.1.0
 */
public final class QueryReader {
    private final JdbcSession session;
    private final PersistentCatalog catalog;
    private final VectorService getService = new VectorService() {
        @Override
        public QueryResp query(io.milvus.grpc.MilvusServiceGrpc.MilvusServiceBlockingStub stub,
                QueryReq request, String clusterId) {
            org.opengauss.milvus.partition.PartitionScope.names(request.getPartitionNames());
            return QueryReader.this.query(request);
        }
    };

    /**
     * Binds query execution to the owning session.
     *
     * @param session the owned serialized JDBC session
     */
    public QueryReader(JdbcSession session) {
        this.session = session;
        catalog = new PersistentCatalog(session);
    }

    /**
     * Reads original primary-key values directly, without converting them into filter text.
     *
     * @param request the official request and its explicitly supported options
     * @return the official response containing projected logical entities
     */
    public GetResp get(GetReq request) {
        Checks.database(request.getDatabaseName());
        ReadRequestChecks.check(request);
        boolean hasIds = request.getIds() != null && !request.getIds().isEmpty();
        if (hasIds) {
            long partitionCount = request.getPartitionNames() == null ? 0L : request.getPartitionNames().size();
            if (request.getPartitionName() != null && !request.getPartitionName().isEmpty()) {
                partitionCount++;
            }
            // The official conversion deduplicates names, so apply the raw input budget first.
            Checks.require(partitionCount <= 1024, "At most 1024 partition names are supported");
        }
        // Only Get's DTO conversion is delegated; the override keeps SQL, IDs and deadlines local.
        return hasIds ? getService.get(null, request) : session.run(sql -> getService.get(null, request));
    }

    /**
     * Evaluates IDs and supported typed expressions within the bounded query window.
     *
     * @param request the official request and its explicitly supported options
     * @return the official query response
     */
    public QueryResp query(QueryReq request) {
        validate(request);
        return session.run(
                sql -> {
                    CollectionDefinition collection =
                            catalog.requireForRead(sql, request.getCollectionName());
                    catalog.lockStorageForRead(sql, collection);
                    org.opengauss.milvus.partition.PartitionScope scope =
                            org.opengauss.milvus.partition.PartitionScope.reads(
                                    sql, catalog, collection, request.getPartitionNames());
                    List<Object> parameters = new ArrayList<>();
                    String ids = RowSelection.predicate(collection.primary(), request.getIds(), parameters);
                    String predicate = RowSelection.visible(collection)
                            + " AND (" + ids + ") AND (" + scope.predicate() + ")";
                    SqlFilter filter = FilterCompiler.compile(
                            collection, request.getFilter(), request.getFilterTemplateValues());
                    int idCount = request.getIds() == null ? 0 : request.getIds().size();
                    Checks.require(idCount + filter.parameters().size() <= RowSelection.MAX_LOGICAL_BINDINGS,
                            "Query binding budget exceeded");
                    parameters.addAll(scope.parameters());
                    parameters.addAll(filter.parameters());
                    Checks.require(parameters.size() + 2 <= EntityWriter.MAX_JDBC_PARAMETERS,
                            "Query JDBC binding budget exceeded");
                    if (Collections.singletonList("count(*)").equals(request.getOutputFields())) {
                        Checks.require(
                                request.getLimit() == 0 && request.getOffset() == 0,
                                "count(*) cannot be paginated");
                        // count(*) counts visible physical versions, including repeated keys.
                        long count = count(sql, collection, predicate + " AND (" + filter.sql() + ")", parameters);
                        return countResponse(count);
                    }
                    Checks.require(
                            request.getIds() != null
                                    || request.getLimit() > 0
                                    || (request.getFilter() != null
                                            && !request.getFilter().trim().isEmpty()),
                            "An unfiltered query requires a positive limit");
                    Projection projection =
                            Projection.of(collection, request.getOutputFields(), true);
                    String command = RowSelection.latest(
                            catalog, collection, predicate, filter.sql(), projection);
                    parameters.add(
                            request.getLimit() == 0
                                    ? 16384 - request.getOffset()
                                    : request.getLimit());
                    parameters.add(request.getOffset());
                    return sql.query(command, rows -> decodeQuery(rows, projection), parameters);
                });
    }

    private QueryResp decodeQuery(java.sql.ResultSet rows, Projection projection)
            throws java.sql.SQLException {
        List<QueryResp.QueryResult> values = new ArrayList<>();
        while (rows.next()) {
            values.add(QueryResp.QueryResult.builder().entity(projection.decode(rows, 1)).build());
        }
        return QueryResp.builder().queryResults(values).build();
    }

    private QueryResp countResponse(long count) {
        QueryResp.QueryResult result =
                QueryResp.QueryResult.builder()
                        .entity(Collections.<String, Object>singletonMap("count(*)", count))
                        .build();
        return QueryResp.builder().queryResults(Collections.singletonList(result)).build();
    }

    private void validate(QueryReq request) {
        Checks.database(request.getDatabaseName());
        ReadRequestChecks.check(request);
        Checks.require(
                request.getLimit() >= 0
                        && request.getOffset() >= 0
                        && request.getLimit() <= 16384
                        && request.getOffset() <= 16384 - request.getLimit(),
                "Query window exceeds 16384");
    }

    private long count(
            SqlContext sql, CollectionDefinition collection, String predicate, List<Object> values)
            throws SQLException {
        return sql.query(
                "SELECT count(*) FROM " + catalog.table(collection) + " WHERE " + predicate,
                rows -> {
                    rows.next();
                    return rows.getLong(1);
                },
                values);
    }
}
