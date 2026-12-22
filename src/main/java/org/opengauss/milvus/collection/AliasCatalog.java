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

import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;

import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Optional;
import java.util.function.Supplier;

/**
 * Owns same-namespace aliases bound to stable physical identities rather than reusable names.
 *
 * @since 0.1.0
 */
public final class AliasCatalog {
    private static final String NAME = "_og_milvus_aliases";
    private static final String MARKER = "og_milvus:v1:catalog:aliases";
    private static final PersistentCatalog.DirectorySpec ALIAS_DIRECTORY =
            new PersistentCatalog.DirectorySpec(
                    NAME,
                    MARKER,
                    "Unknown alias catalog ownership or version",
                    "Unknown alias catalog ownership or version");

    private final Supplier<String> schema;

    /**
     * Shares the already locked collection namespace.
     *
     * @param schema the schema frozen by the owning transaction
     */
    public AliasCatalog(Supplier<String> schema) {
        this.schema = schema;
    }

    private String directory() {
        return PersistentCatalog.quote(schema.get()) + "." + PersistentCatalog.quote(NAME);
    }

    private boolean isPresent(SqlContext sql) throws SQLException {
        return PersistentCatalog.probeDirectory(sql, schema.get(), ALIAS_DIRECTORY);
    }

    private void initialize(SqlContext sql) throws SQLException {
        if (!isPresent(sql)) {
            sql.update(
                    "CREATE TABLE "
                            + directory()
                            + " (alias TEXT PRIMARY KEY, collection_physical TEXT NOT NULL REFERENCES "
                            + PersistentCatalog.quote(schema.get())
                            + "._og_milvus_collections(physical_name) ON DELETE CASCADE)");
            sql.update("COMMENT ON TABLE " + directory() + " IS '" + MARKER + "'");
        }
    }

    /**
     * Looks up an alias using pure SELECT without creating a directory or taking table locks.
     *
     * @param sql the transaction executor
     * @param alias the logical alias name
     * @return the stable target table identity when registered
     * @throws SQLException when lookup fails
     */
    public Optional<String> target(SqlContext sql, String alias) throws SQLException {
        if (!isPresent(sql)) {
            return Optional.empty();
        }
        Optional<String> result =
                sql.query(
                        "SELECT collection_physical FROM " + directory() + " WHERE alias=?",
                        rows -> rows.next() ? Optional.of(rows.getString(1)) : Optional.empty(),
                        Collections.singletonList(alias));
        if (result.isPresent()) {
            Checks.require(
                    result.get().matches("_og_data_[a-f0-9]{32}"), "Invalid alias target identity");
        }
        return result;
    }

    /**
     * Publishes an idempotent create or a required existing alias retarget.
     *
     * @param sql the executor while the collection catalog lock is held
     * @param alias the validated alias name
     * @param table the validated stable target identity
     * @param isAlter whether an existing alias is required
     * @throws SQLException when persistence fails
     */
    public void put(SqlContext sql, String alias, String table, boolean isAlter)
            throws SQLException {
        initialize(sql);
        Optional<String> existing = target(sql, alias);
        if (isAlter) {
            Checks.require(existing.isPresent(), "Alias does not exist");
            sql.update(
                    "UPDATE " + directory() + " SET collection_physical=? WHERE alias=?",
                    Arrays.asList(table, alias));
        } else if (existing.isPresent()) {
            Checks.require(table.equals(existing.get()), "Alias belongs to another collection");
        } else {
            sql.update(
                    "INSERT INTO " + directory() + " (alias,collection_physical) VALUES (?,?)",
                    Arrays.asList(alias, table));
        }
    }

    /**
     * Lists aliases for one stable target, independently of its current logical name.
     *
     * @param sql the executor while the collection catalog lock is held
     * @param table the stable target identity
     * @return sorted independent alias names
     * @throws SQLException when lookup fails
     */
    public List<String> names(SqlContext sql, String table) throws SQLException {
        if (!isPresent(sql)) {
            return new ArrayList<>();
        }
        return sql.query(
                "SELECT alias FROM "
                        + directory()
                        + " WHERE collection_physical=? ORDER BY alias",
                rows -> {
                    List<String> result = new ArrayList<>();
                    while (rows.next()) {
                        result.add(rows.getString(1));
                    }
                    return result;
                },
                Collections.singletonList(table));
    }

    /**
     * Removes only the alias; missing aliases are idempotent.
     *
     * @param sql the executor while the collection catalog lock is held
     * @param alias the validated alias name
     * @throws SQLException when deletion fails
     */
    public void remove(SqlContext sql, String alias) throws SQLException {
        if (isPresent(sql)) {
            sql.update(
                    "DELETE FROM " + directory() + " WHERE alias=?",
                    Collections.singletonList(alias));
        }
    }

    /**
     * Removes only an owned empty directory when deleting an empty logical database.
     *
     * @param sql the executor while the collection catalog lock is held
     * @throws SQLException when dependency protection prevents deletion
     */
    public void dropEmptyDirectory(SqlContext sql) throws SQLException {
        if (isPresent(sql)) {
            boolean hasAliases =
                    sql.query(
                            "SELECT EXISTS(SELECT 1 FROM " + directory() + ")",
                            rows -> {
                                rows.next();
                                return rows.getBoolean(1);
                            },
                            Collections.emptyList());
            Checks.require(!hasAliases, "Aliases protect this logical database");
            sql.update("DROP TABLE " + directory() + " RESTRICT");
        }
    }
}
