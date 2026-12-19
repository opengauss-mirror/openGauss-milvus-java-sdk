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

package org.opengauss.milvus.partition;

import io.milvus.v2.service.partition.request.LoadPartitionsReq;
import io.milvus.v2.service.partition.request.ReleasePartitionsReq;
import io.milvus.v2.service.partition.response.GetPartitionStatsResp;

import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;

import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * Implements partition administration through the same frozen namespace and transaction owner.
 *
 * @since 0.1.0
 */
public final class PartitionOperations {
    private final JdbcSession session;
    private final PersistentCatalog catalog;
    private final PartitionCatalog partitions;

    /**
     * Uses the public client's already frozen route.
     *
     * @param session the serialized transaction owner
     */
    public PartitionOperations(JdbcSession session) {
        this.session = session;
        catalog = new PersistentCatalog(session);
        partitions = new PartitionCatalog(catalog);
    }

    /**
     * Creates a named partition without publishing a partial physical migration.
     *
     * @param collection the collection or alias name
     * @param name the partition name
     */
    public void create(String collection, String name) {
        Checks.name(collection);
        Checks.name(name);
        session.run(
                sql -> {
                    partitions.create(sql, catalog.lockSharedAndRequireForUpdate(sql, collection), name);
                    return Boolean.TRUE;
                });
    }

    /**
     * Drops an unloaded named partition, accepting a missing partition.
     *
     * @param collection the collection or alias name
     * @param name the partition name
     */
    public void drop(String collection, String name) {
        Checks.name(collection);
        Checks.name(name);
        session.run(
                sql -> {
                    partitions.drop(sql, catalog.lockSharedAndRequireForUpdate(sql, collection), name);
                    return Boolean.TRUE;
                });
    }

    /**
     * Reports managed partition membership independently of row count.
     *
     * @param collection the collection or alias name
     * @param name the partition name
     * @return whether the partition exists
     */
    public boolean has(String collection, String name) {
        Checks.name(collection);
        Checks.name(name);
        return session.run(sql -> catalog.requireForRead(sql, collection).hasPartition(name));
    }

    /**
     * Lists only registered partition names, including the default partition.
     *
     * @param collection the collection or alias name
     * @return an independent list matching the official Java return type
     */
    public List<String> list(String collection) {
        Checks.name(collection);
        return session.run(sql -> catalog.requireForRead(sql, collection).partitionNames());
    }

    /**
     * Counts physical versions in one existing partition without requiring it to be loaded.
     *
     * @param collection the collection or alias name
     * @param name the explicit partition name
     * @return the official physical-version statistics
     */
    public GetPartitionStatsResp stats(String collection, String name) {
        Checks.name(collection);
        Checks.name(name);
        return session.run(
                sql -> {
                    CollectionDefinition definition = catalog.requireForRead(sql, collection);
                    PartitionScope scope = PartitionScope.mutation(definition, name);
                    catalog.lockStorageForRead(sql, definition);
                    long count =
                            sql.query(
                                    "SELECT count(*) FROM "
                                            + catalog.table(definition)
                                            + " WHERE "
                                            + scope.predicate(),
                                    rows -> {
                                        rows.next();
                                        return rows.getLong(1);
                                    },
                                    scope.parameters());
                    return GetPartitionStatsResp.builder()
                            .numOfEntities(count)
                            .stats(Collections.singletonMap("row_count", String.valueOf(count)))
                            .build();
                });
    }

    /**
     * Enables read admission only after validating every requested target and index.
     *
     * @param request the official partition loading request
     */
    public void load(LoadPartitionsReq request) {
        Checks.name(request.getCollectionName());
        Checks.require(request != null && request.getClass() == LoadPartitionsReq.class,
                "Custom LoadPartitionsReq subclasses are unsupported");
        LoadPartitionsReq defaults = LoadPartitionsReq.builder().build();
        Checks.require(Objects.equals(request.getNumReplicas(), defaults.getNumReplicas()),
                "Unsupported parameter: numReplicas");
        Checks.require(Objects.equals(request.getSync(), defaults.getSync()),
                "Unsupported parameter: sync");
        Checks.require(Objects.equals(request.getTimeout(), defaults.getTimeout()),
                "Unsupported parameter: timeout");
        Checks.require(Objects.equals(request.getRefresh(), defaults.getRefresh()),
                "Unsupported parameter: refresh");
        Checks.require(Objects.equals(request.getLoadFields(), defaults.getLoadFields()),
                "Unsupported parameter: loadFields");
        Checks.require(Objects.equals(request.getSkipLoadDynamicField(), defaults.getSkipLoadDynamicField()),
                "Unsupported parameter: skipLoadDynamicField");
        Checks.require(Objects.equals(request.getResourceGroups(), defaults.getResourceGroups()),
                "Unsupported parameter: resourceGroups");
        session.run(
                sql -> {
                    CollectionDefinition definition =
                            catalog.lockSharedAndRequireForUpdate(sql, request.getCollectionName());
                    org.opengauss.milvus.index.IndexSet.decode(
                                    catalog.indexes(sql, definition.getName()), definition)
                            .verifyForLoad(sql, catalog, definition);
                    partitions.load(sql, definition, request.getPartitionNames(), true);
                    return Boolean.TRUE;
                });
    }

    /**
     * Releases exactly the validated requested partition set.
     *
     * @param request the official partition release request
     */
    public void release(ReleasePartitionsReq request) {
        Checks.name(request.getCollectionName());
        session.run(
                sql -> {
                    CollectionDefinition definition =
                            catalog.lockSharedAndRequireForUpdate(sql, request.getCollectionName());
                    partitions.load(
                            sql,
                            definition,
                            request.getPartitionNames(),
                            false);
                    return Boolean.TRUE;
                });
    }
}
