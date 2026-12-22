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
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;

import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;

/**
 * Binds validated partition names as SQL values before windows or logical-key deduplication.
 *
 * @since 0.1.0
 */
public final class PartitionScope {
    private final String predicate;
    private final List<Object> parameters;

    private PartitionScope(CollectionDefinition collection, List<String> names) {
        if (!collection.hasPartitionStorage() || names.isEmpty()) {
            predicate = "TRUE";
            parameters = Collections.emptyList();
        } else if (names.size() == 1) {
            predicate = "\"_og_partition\" IN (?)";
            parameters = Collections.singletonList(names.get(0));
        } else {
            // Checks.name excludes commas. Keep one binding even for large peer catalogs.
            predicate = "\"_og_partition\" = ANY(pg_catalog.string_to_array(?::text, ','))";
            parameters = Collections.singletonList(String.join(",", names));
        }
    }

    /**
     * Normalizes a bounded explicit name list without retaining caller-owned collections.
     *
     * @param requested the optional names
     * @return an independent ordered set represented as a list
     */
    public static List<String> names(List<String> requested) {
        Checks.require(
                requested == null || requested.size() <= 1024,
                "At most 1024 partition names are supported");
        LinkedHashSet<String> names = new LinkedHashSet<>();
        if (requested != null) {
            for (String name : requested) {
                Checks.name(name);
                names.add(name);
            }
        }
        return new ArrayList<>(names);
    }

    /**
     * Resolves the single insertion/upsert destination, defaulting only an omitted name.
     *
     * @param collection the locked definition
     * @param requested the optional single partition name
     * @return the validated destination
     */
    public static String writeName(CollectionDefinition collection, String requested) {
        String name = requested == null || requested.isEmpty() ? "_default" : requested;
        Checks.name(name);
        Checks.require(collection.hasPartition(name), "partition not found");
        return name;
    }

    /**
     * Resolves reads to explicit loaded partitions or all currently loaded partitions.
     *
     * @param sql the current transaction executor
     * @param catalog the shared collection directory
     * @param collection the locked definition
     * @param requested the optional explicit partition list
     * @return the bound read predicate
     * @throws SQLException if the legacy load-state lookup fails
     */
    public static PartitionScope reads(
            SqlContext sql,
            PersistentCatalog catalog,
            CollectionDefinition collection,
            List<String> requested)
            throws SQLException {
        List<String> explicit = names(requested);
        List<String> candidates = explicit.isEmpty() ? collection.partitionNames() : explicit;
        List<String> loaded = new ArrayList<>();
        boolean hasStorage = collection.hasPartitionStorage();
        boolean isLegacyLoaded = hasStorage || catalog.loaded(sql, collection.getName());
        for (String name : candidates) {
            Checks.require(hasStorage || collection.hasPartition(name), "partition not found");
            boolean isLoaded = hasStorage ? collection.partitionLoaded(name) : isLegacyLoaded;
            Checks.require(explicit.isEmpty() || isLoaded, "Partition is not loaded");
            if (isLoaded) {
                loaded.add(name);
            }
        }
        Checks.require(!loaded.isEmpty(), "Collection has no loaded partitions");
        Checks.require(
                PartitionCatalog.indexesCoverVectors(sql, catalog, collection),
                "Create an index for every vector field before loading");
        return new PartitionScope(collection, loaded);
    }

    /**
     * Restricts mutation retirement to a requested partition, accepting all when omitted.
     *
     * @param collection the locked definition
     * @param requested the optional single partition name
     * @return the bound mutation predicate
     */
    public static PartitionScope mutation(CollectionDefinition collection, String requested) {
        return requested == null || requested.isEmpty()
                ? new PartitionScope(collection, Collections.emptyList())
                : new PartitionScope(
                        collection, Collections.singletonList(writeName(collection, requested)));
    }

    /**
     * Returns only generated SQL, never user-supplied expressions.
     *
     * @return the partition predicate
     */
    public String predicate() {
        return predicate;
    }

    /**
     * Returns an immutable ordered parameter list.
     *
     * @return the bound partition values
     */
    public List<Object> parameters() {
        return parameters;
    }
}
