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

import io.milvus.v2.common.IndexBuildState;
import io.milvus.v2.service.index.request.DescribeIndexReq;
import io.milvus.v2.service.index.request.DropIndexReq;
import io.milvus.v2.service.index.request.ListIndexesReq;
import io.milvus.v2.service.index.response.DescribeIndexResp;

import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;

import java.sql.SQLException;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * Inspects and removes the single supported vector index without adopting external structures.
 *
 * @since 0.1.0
 */
public final class IndexInspection {
    private final JdbcSession session;
    private final PersistentCatalog catalog;

    /**
     * Shares the client's serialized namespace and transaction scope.
     *
     * @param session the owned JDBC session
     */
    public IndexInspection(JdbcSession session) {
        this.session = session;
        catalog = new PersistentCatalog(session);
    }

    /**
     * Lists registered logical names, optionally restricted to one vector field.
     *
     * @param request the official list request
     * @return zero or one registered index name
     */
    public List<String> list(ListIndexesReq request) {
        Checks.database(request.getDatabaseName());
        Checks.require(request != null && request.getClass() == ListIndexesReq.class,
                "Custom ListIndexesReq subclasses are unsupported");
        return session.run(
                sql -> {
                    CollectionDefinition collection =
                            catalog.requireForRead(sql, request.getCollectionName());
                    IndexSet indexes =
                            IndexSet.decode(catalog.indexes(sql, collection.getName()), collection);
                    List<String> names = new java.util.ArrayList<>();
                    for (IndexDefinition index : indexes.matching(request.getFieldName(), null)) {
                        new PhysicalIndex(catalog).verify(sql, collection, index);
                        names.add(index.getIndexName());
                    }
                    return names;
                });
    }

    /**
     * Reports completed SQL DDL; Milvus segment row progress is unavailable and remains zero.
     *
     * @param request the official describe request
     * @return independent official index descriptions
     */
    public DescribeIndexResp describe(DescribeIndexReq request) {
        Checks.database(request.getDatabaseName());
        Checks.require(request != null && request.getClass() == DescribeIndexReq.class,
                "Custom DescribeIndexReq subclasses are unsupported");
        DescribeIndexReq defaults = DescribeIndexReq.builder().collectionName(request.getCollectionName()).build();
        Checks.require(Objects.equals(request.getTimestamp(), defaults.getTimestamp()),
                "Unsupported parameter: timestamp");
        return session.run(
                sql -> {
                    CollectionDefinition collection =
                            catalog.requireForRead(sql, request.getCollectionName());
                    IndexSet indexes =
                            IndexSet.decode(catalog.indexes(sql, collection.getName()), collection);
                    List<DescribeIndexResp.IndexDesc> descriptions = new java.util.ArrayList<>();
                    List<IndexDefinition> selected =
                            indexes.matching(request.getFieldName(), request.getIndexName());
                    for (IndexDefinition index : selected) {
                        descriptions.add(describeOne(sql, collection, index));
                    }
                    Checks.require(!descriptions.isEmpty(), "Index does not exist");
                    return DescribeIndexResp.builder().indexDescriptions(descriptions).build();
                });
    }

    /**
     * Removes an unloaded registered index and physical storage in one transaction.
     *
     * @param request the official drop request
     */
    public void drop(DropIndexReq request) {
        Checks.database(request.getDatabaseName());
        Checks.require(request != null && request.getClass() == DropIndexReq.class,
                "Custom DropIndexReq subclasses are unsupported");
        session.run(
                sql -> {
                    CollectionDefinition collection =
                            catalog.lockSharedAndRequireForUpdate(sql, request.getCollectionName());
                    IndexSet indexes =
                            IndexSet.decode(catalog.indexes(sql, collection.getName()), collection);
                    Optional<IndexDefinition> index =
                            indexes.select(request.getFieldName(), request.getIndexName());
                    if (index.isPresent()) {
                        Checks.require(
                                !catalog.loaded(sql, collection.getName()),
                                "Release all partitions before dropping an index");
                        lockForDrop(sql, collection, index.get());
                        new PhysicalIndex(catalog).drop(sql, collection, index.get());
                        List<IndexDefinition> remaining = indexes.all();
                        remaining.removeIf(
                                value -> value.getIndexName().equals(index.get().getIndexName()));
                        catalog.indexes(
                                sql,
                                collection.getName(),
                                IndexSet.of(remaining, collection).encode());
                    }
                    return Boolean.TRUE;
                });
    }

    private DescribeIndexResp.IndexDesc describeOne(
            org.opengauss.milvus.connection.SqlContext sql,
            CollectionDefinition collection,
            IndexDefinition index)
            throws java.sql.SQLException {
        long identity = new PhysicalIndex(catalog).verify(sql, collection, index);
        Map<String, String> parameters = new LinkedHashMap<>();
        index.getParameters().forEach((key, value) -> parameters.put(key, value.toString()));
        if (index.getSparseBuildDropRatio() != null) {
            parameters.put("drop_ratio_build", index.getSparseBuildDropRatio().toString());
        }
        index.getBm25Parameters().forEach((key, value) -> parameters.put(key, value.toString()));
        DescribeIndexResp.IndexDesc description =
                DescribeIndexResp.IndexDesc.builder()
                        .fieldName(index.getFieldName())
                        .indexName(index.getIndexName())
                        .id(identity)
                        .indexType(index.getIndexType())
                        .metricType(index.getMetric())
                        .extraParams(parameters)
                        .indexState(IndexBuildState.Finished)
                        .indexFailedReason("")
                        .properties(
                                Collections.singletonMap(
                                        "adapter_execution",
                                        index.isBm25()
                                                ? "BM25"
                                                : index.isPhysical() ? "ANN" : "EXACT"))
                        .build();
        return description;
    }

    private void lockForDrop(SqlContext sql, CollectionDefinition collection, IndexDefinition index)
            throws SQLException {
        if (index.isPhysical()) {
            catalog.lockStorageForDdl(sql, collection);
            return;
        }
        if (index.isBm25()) {
            catalog.lockRows(sql, collection);
        }
    }
}
