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

import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.collection.request.RefreshLoadReq;
import io.milvus.v2.service.index.request.CreateIndexReq;

import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.partition.PartitionCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;

import java.sql.SQLException;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Durable vector index creation and logical load/release state.
 *
 * @since 0.1.0
 */
public final class IndexOperations {
    private final JdbcSession session;
    private final PersistentCatalog catalog;

    /**
     * Binds index and availability state to the client's owned session.
     *
     * @param session the owned serialized JDBC session
     */
    public IndexOperations(JdbcSession session) {
        this.session = session;
        catalog = new PersistentCatalog(session);
    }

    /**
     * Registers an exact contract or builds an explicitly requested physical ANN index.
     *
     * @param request the official request and its explicitly supported options
     */
    public void create(CreateIndexReq request) {
        Checks.database(request.getDatabaseName());
        Checks.require(request != null && request.getClass() == CreateIndexReq.class,
                "Custom CreateIndexReq subclasses are unsupported");
        CreateIndexReq defaults = CreateIndexReq.builder().collectionName(request.getCollectionName()).build();
        Checks.require(Objects.equals(request.getSync(), defaults.getSync()),
                "Unsupported parameter: sync");
        Checks.require(Objects.equals(request.getTimeout(), defaults.getTimeout()),
                "Unsupported parameter: timeout");
        session.run(
                sql -> {
                    CollectionDefinition collection =
                            catalog.lockSharedAndRequireForUpdate(sql, request.getCollectionName());
                    IndexSet registered = IndexSet.decode(catalog.indexes(sql, collection.getName()), collection);
                    register(sql, collection, IndexSet.requested(request.getIndexParams(), collection, registered),
                            registered);
                    return null;
                });
    }

    /**
     * Builds the already parsed initial index batch for the collection created by this operation.
     *
     * @param created the collection created by the base step
     * @param identity the OID committed by the base step
     * @param requested the validated initial indexes
     */
    public void createInitial(CollectionDefinition created, long identity, IndexSet requested) {
        session.run(sql -> {
            catalog.lockStructureIfPresent(sql);
            CollectionDefinition collection = catalog.requireCreatedForUpdate(sql, created, identity, true);
            IndexSet registered = IndexSet.decode(catalog.indexes(sql, collection.getName()), collection);
            register(sql, collection, requested, registered);
            return null;
        });
    }

    private void register(SqlContext sql, CollectionDefinition collection, IndexSet requested, IndexSet registered)
            throws SQLException {
        acquireRegistrationLock(sql, collection, requested, registered);
        List<IndexDefinition> combined = registered.all();
        CollectionDefinition updated = collection;
        PhysicalIndex physical = new PhysicalIndex(catalog);
        for (IndexDefinition definition : requested.all()) {
            Optional<IndexDefinition> existing = registered.select(definition.getFieldName(), null);
            if (existing.isPresent()) {
                Checks.require(
                        existing.get().sameConfiguration(definition),
                        "An incompatible index already exists");
                physical.verify(sql, updated, existing.get());
            } else {
                Checks.require(
                        registered.matching(null, definition.getIndexName()).isEmpty(),
                        "An index with this name already exists");
                updated = physical.create(sql, updated, definition);
                combined.add(definition);
            }
        }
        if (collection.hasMultipleVectors()
                && !registered.coversVectorFields(collection)
                && catalog.loaded(sql, collection.getName())) {
            // Older createCollection versions could publish partial load admission.
            catalog.replace(sql, updated.withPartitionLoading(updated.partitionNames(), false));
        }
        catalog.indexes(sql, updated.getName(), IndexSet.of(combined, updated).encode());
    }

    /**
     * Marks a collection as available after validating its index and load options.
     *
     * @param request the official request and its explicitly supported options
     */
    public void load(LoadCollectionReq request) {
        Checks.database(request.getDatabaseName());
        Checks.require(request != null && request.getClass() == LoadCollectionReq.class,
                "Custom LoadCollectionReq subclasses are unsupported");
        LoadCollectionReq defaults = LoadCollectionReq.builder().build();
        Checks.require(Objects.equals(request.getNumReplicas(), defaults.getNumReplicas()),
                "Unsupported parameter: numReplicas");
        Checks.require(Objects.equals(request.getAsync(), defaults.getAsync()),
                "Unsupported parameter: async");
        Checks.require(Objects.equals(request.getSync(), defaults.getSync()),
                "Unsupported parameter: sync");
        Checks.require(Objects.equals(request.getTimeout(), defaults.getTimeout()),
                "Unsupported parameter: timeout");
        Checks.require(Objects.equals(request.getLoadFields(), defaults.getLoadFields()),
                "Unsupported parameter: loadFields");
        Checks.require(Objects.equals(request.getSkipLoadDynamicField(), defaults.getSkipLoadDynamicField()),
                "Unsupported parameter: skipLoadDynamicField");
        Checks.require(Objects.equals(request.getResourceGroups(), defaults.getResourceGroups()),
                "Unsupported parameter: resourceGroups");
        validateAdmission(request.getCollectionName(), Boolean.TRUE.equals(request.getRefresh()), null, 0L);
    }

    /**
     * Loads the verified collection created in this request after initial index publication.
     *
     * @param created the collection created by the base step
     * @param identity the committed OID of its table
     */
    public void loadCreated(CollectionDefinition created, long identity) {
        validateAdmission(created.getName(), false, created, identity);
    }

    /**
     * Checks the current collection admission and index contracts without changing load state.
     *
     * @param request the official refresh request
     */
    public void refresh(RefreshLoadReq request) {
        Checks.database(request.getDatabaseName());
        Checks.require(request != null && request.getClass() == RefreshLoadReq.class,
                "Custom RefreshLoadReq subclasses are unsupported");
        RefreshLoadReq defaults = RefreshLoadReq.builder().build();
        Checks.require(Objects.equals(request.getAsync(), defaults.getAsync()),
                "Unsupported parameter: async");
        Checks.require(Objects.equals(request.getSync(), defaults.getSync()),
                "Unsupported parameter: sync");
        Checks.require(Objects.equals(request.getTimeout(), defaults.getTimeout()),
                "Unsupported parameter: timeout");
        validateAdmission(request.getCollectionName(), true, null, 0L);
    }

    private void validateAdmission(String name, boolean isRefresh,
            CollectionDefinition created, long identity) {
        Checks.name(name);
        session.run(
                sql -> {
                    CollectionDefinition collection;
                    if (isRefresh) {
                        collection = catalog.requireForRead(sql, name);
                    } else {
                        catalog.lockStructureIfPresent(sql);
                        collection = created == null
                                ? catalog.requireForUpdate(sql, name)
                                : catalog.requireCreatedForUpdate(sql, created, identity, false);
                    }
                    PartitionCatalog partitions = new PartitionCatalog(catalog);
                    if (isRefresh) {
                        Checks.require(
                                partitions.loaded(sql, collection, null),
                                "Collection has no loaded partitions");
                    }
                    IndexSet.decode(catalog.indexes(sql, collection.getName()), collection)
                            .verifyForLoad(sql, catalog, collection);
                    if (!isRefresh) {
                        catalog.replace(sql, collection.withPartitionLoading(collection.partitionNames(), true));
                    }
                    return null;
                });
    }

    /**
     * Releases the logical query state without claiming to evict database shared buffers.
     *
     * @param name the logical resource name or configuration key
     */
    public void release(String name) {
        session.run(
                sql -> {
                    CollectionDefinition collection =
                            catalog.lockSharedAndRequireForUpdate(sql, name);
                    catalog.replace(sql, collection.withPartitionLoading(collection.partitionNames(), false));
                    return null;
                });
    }

    /**
     * Returns the persisted logical availability state.
     *
     * @param name the logical resource name or configuration key
     * @return the persisted logical availability state
     */
    public boolean isLoaded(String name) {
        return isLoaded(name, null);
    }

    /**
     * Returns actual read admission for a partition or any partition when omitted.
     *
     * @param name the collection or alias name
     * @param partition the optional single partition name
     * @return the persisted admission state
     */
    public boolean isLoaded(String name, String partition) {
        return session.run(
                sql -> {
                    CollectionDefinition collection = catalog.requireForRead(sql, name);
                    return new org.opengauss.milvus.partition.PartitionCatalog(catalog)
                            .loaded(sql, collection, partition);
                });
    }

    private void acquireRegistrationLock(
            SqlContext sql, CollectionDefinition collection, IndexSet requested, IndexSet registered)
            throws SQLException {
        boolean shouldLockDdl = false;
        boolean shouldLockRows = false;
        for (IndexDefinition definition : requested.all()) {
            if (registered.select(definition.getFieldName(), null).isPresent()) {
                continue;
            }
            if (definition.isPhysical()) {
                shouldLockDdl = true;
            }
            if (definition.isBm25()) {
                shouldLockRows = true;
            }
        }
        if (shouldLockDdl) {
            catalog.lockStorageForDdl(sql, collection);
            return;
        }
        if (shouldLockRows) {
            catalog.lockRows(sql, collection);
        }
    }
}
