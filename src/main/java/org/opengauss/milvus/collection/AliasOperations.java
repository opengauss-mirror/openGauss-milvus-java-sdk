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

package org.opengauss.milvus.collection;

import io.milvus.v2.service.utility.response.DescribeAliasResp;
import io.milvus.v2.service.utility.response.ListAliasResp;

import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;

import java.util.Optional;

/**
 * Atomically resolves alias and rename operations under the shared collection name lock.
 *
 * @since 0.1.0
 */
public final class AliasOperations {
    private final JdbcSession session;
    private final PersistentCatalog catalog;

    /**
     * Uses the route already frozen by the public client.
     *
     * @param session the serialized transaction owner
     */
    public AliasOperations(JdbcSession session) {
        this.session = session;
        catalog = new PersistentCatalog(session);
    }

    /**
     * Creates or retargets an alias to a stable collection identity.
     *
     * @param name the target collection or alias
     * @param alias the alias being published
     * @param isAlter whether the alias must already exist
     */
    public void put(String name, String alias, boolean isAlter) {
        Checks.name(name);
        Checks.name(alias);
        session.run(
                sql -> {
                    Checks.require(
                            catalog.lockStructureIfPresent(sql),
                            "Collection catalog is not initialized");
                    CollectionDefinition target = catalog.requireForRead(sql, name);
                    Optional<CollectionDefinition> occupied = catalog.find(sql, alias);
                    Checks.require(
                            !occupied.isPresent() || !occupied.get().getName().equals(alias),
                            "A collection occupies the alias name");
                    java.util.Map<String, String> targets = new java.util.TreeMap<>();
                    targets.put(target.getTableName(), target.getName());
                    occupied.ifPresent(value -> targets.put(value.getTableName(), value.getName()));
                    java.util.List<CollectionDefinition> locked = new java.util.ArrayList<>();
                    for (String canonical : targets.values()) {
                        locked.add(catalog.requireForUpdate(sql, canonical));
                    }
                    for (CollectionDefinition value : locked) {
                        catalog.lockRows(sql, value);
                    }
                    catalog.aliases().put(sql, alias, target.getTableName(), isAlter);
                    return Boolean.TRUE;
                });
    }

    /**
     * Drops only an alias and accepts a missing alias.
     *
     * @param alias the alias name
     */
    public void drop(String alias) {
        Checks.name(alias);
        session.run(
                sql -> {
                    if (catalog.lockStructureIfPresent(sql)) {
                        if (catalog.aliases().target(sql, alias).isPresent()) {
                            catalog.lockRows(sql, catalog.requireForUpdate(sql, alias));
                            catalog.aliases().remove(sql, alias);
                        }
                    }
                    return Boolean.TRUE;
                });
    }

    /**
     * Describes the current canonical name for an existing stable alias target.
     *
     * @param alias the alias name
     * @param database the effective logical database
     * @return an independent official response
     */
    public DescribeAliasResp describe(String alias, String database) {
        Checks.name(alias);
        return session.run(
                sql -> {
                    CollectionDefinition target = catalog.requireAliasForRead(sql, alias);
                    return DescribeAliasResp.builder()
                            .databaseName(database)
                            .collectionName(target.getName())
                            .alias(alias)
                            .build();
                });
    }

    /**
     * Lists aliases of one collection, accepting a target alias as input.
     *
     * @param name the collection or alias name
     * @param database the effective logical database
     * @return the official response with its singular alias list property
     */
    public ListAliasResp list(String name, String database) {
        Checks.name(name);
        return session.run(
                sql -> {
                    CollectionDefinition target = catalog.requireForRead(sql, name);
                    return ListAliasResp.builder()
                            .dbName(database)
                            .collectionName(target.getName())
                            .alias(catalog.aliases().names(sql, target.getTableName()))
                            .build();
                });
    }

    /**
     * Renames a canonical collection in the same logical database without reallocating storage.
     *
     * @param name the existing canonical collection name
     * @param newName the unused new collection name
     */
    public void rename(String name, String newName) {
        Checks.name(name);
        Checks.name(newName);
        Checks.require(!name.equals(newName), "The new collection name must differ");
        session.run(
                sql -> {
                    Checks.require(
                            catalog.lockStructureIfPresent(sql),
                            "Collection catalog is not initialized");
                    CollectionDefinition target = catalog.requireForUpdate(sql, name);
                    Checks.require(name.equals(target.getName()), "Cannot rename through an alias");
                    Checks.require(
                            !catalog.find(sql, newName).isPresent(), "The new name is already occupied");
                    catalog.lockRows(sql, target);
                    catalog.rename(sql, target, newName);
                    return Boolean.TRUE;
                });
    }
}
