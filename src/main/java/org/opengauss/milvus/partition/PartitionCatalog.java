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

import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.index.IndexSet;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;

import java.sql.SQLException;
import java.util.Collections;
import java.util.List;

/**
 * Shares the stable collection identity, directory transaction and physical row storage.
 *
 * @since 0.1.0
 */
public final class PartitionCatalog {
    private final PersistentCatalog catalog;

    /**
     * Shares an already locked collection directory.
     *
     * @param catalog the frozen namespace directory
     */
    public PartitionCatalog(PersistentCatalog catalog) {
        this.catalog = catalog;
    }

    /**
     * Atomically enables default-partition storage before newer catalog features are published.
     *
     * @param sql the current transaction executor
     * @param collection the locked definition
     * @return the upgraded or existing definition
     * @throws SQLException if migration fails
     */
    public CollectionDefinition enable(SqlContext sql, CollectionDefinition collection)
            throws SQLException {
        if (collection.hasPartitionStorage()) {
            return collection;
        }
        CollectionDefinition updated =
                collection.withPartitions(catalog.loaded(sql, collection.getName()));
        catalog.lockStorageForDdl(sql, collection);
        sql.update(
                "ALTER TABLE "
                        + catalog.table(collection)
                        + " ADD COLUMN \"__partition\" VARCHAR(255) NOT NULL DEFAULT '_default'");
        catalog.replace(sql, updated);
        return updated;
    }

    /**
     * Creates a partition idempotently and inherits the current collection read admission.
     *
     * @param sql the current transaction executor
     * @param collection the locked collection definition
     * @param name the validated new name
     * @throws SQLException if DDL or metadata publication fails
     */
    public void create(SqlContext sql, CollectionDefinition collection, String name)
            throws SQLException {
        Checks.name(name);
        if (collection.hasPartition(name)) {
            return;
        }
        Checks.require(
                collection.partitionNames().size() < 1024, "At most 1024 partitions are supported");
        CollectionDefinition enabled = enable(sql, collection);
        persist(sql, enabled.withPartition(name, catalog.loaded(sql, collection.getName())));
    }

    /**
     * Removes only an unloaded nondefault partition and all its physical versions atomically.
     *
     * @param sql the current transaction executor
     * @param collection the locked definition
     * @param name the validated partition name
     * @throws SQLException if data removal or metadata publication fails
     */
    public void drop(SqlContext sql, CollectionDefinition collection, String name)
            throws SQLException {
        Checks.name(name);
        Checks.require(!"_default".equals(name), "The default partition is protected");
        if (!collection.hasPartition(name)) {
            return;
        }
        CollectionDefinition updated = collection.withoutPartition(name);
        catalog.lockRows(sql, collection);
        sql.update(
                "DELETE FROM " + catalog.table(collection) + " WHERE \"__partition\"=?",
                Collections.singletonList(name));
        persist(sql, updated);
        new org.opengauss.milvus.function.Bm25Catalog(catalog).synchronize(sql, updated);
    }

    /**
     * Validates all targets before publishing any state change.
     *
     * @param sql the current transaction executor
     * @param collection the locked definition
     * @param requested the explicit existing names
     * @param isLoaded the new read-admission state
     * @throws SQLException if persistence fails
     */
    public void load(
            SqlContext sql,
            CollectionDefinition collection,
            List<String> requested,
            boolean isLoaded)
            throws SQLException {
        List<String> names = PartitionScope.names(requested);
        Checks.require(
                !names.isEmpty() && names.stream().allMatch(collection::hasPartition),
                "Unknown partition load target");
        if (collection.hasPartitionStorage()) {
            persist(sql, collection.withPartitionLoading(names, isLoaded));
        } else {
            catalog.loaded(sql, collection.getName(), isLoaded);
        }
    }

    private void persist(SqlContext sql, CollectionDefinition collection) throws SQLException {
        catalog.replace(sql, collection);
        boolean hasLoaded = false;
        for (String name : collection.partitionNames()) {
            hasLoaded |= collection.partitionLoaded(name);
        }
        catalog.loaded(sql, collection.getName(), hasLoaded);
    }

    /**
     * Reports actual read admission rather than transient native server metadata anomalies.
     *
     * @param sql the current transaction executor
     * @param collection the locked definition
     * @param name the optional single partition name
     * @return whether the target is loaded, or any partition when no target is supplied
     * @throws SQLException if a legacy state read fails
     */
    public boolean loaded(SqlContext sql, CollectionDefinition collection, String name)
            throws SQLException {
        String selected = name == null || name.isEmpty() ? null : PartitionScope.writeName(collection, name);
        boolean isLoaded =
                selected != null && collection.hasPartitionStorage()
                        ? collection.partitionLoaded(selected)
                        : catalog.loaded(sql, collection.getName());
        return isLoaded && indexesCoverVectors(sql, catalog, collection);
    }

    static boolean indexesCoverVectors(
            SqlContext sql, PersistentCatalog catalog, CollectionDefinition collection)
            throws SQLException {
        return !collection.hasMultipleVectors()
                || IndexSet.decode(catalog.indexes(sql, collection.getName()), collection)
                        .coversVectorFields(collection);
    }
}
