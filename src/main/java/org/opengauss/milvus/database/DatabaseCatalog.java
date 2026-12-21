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

package org.opengauss.milvus.database;

import io.milvus.v2.service.database.request.CreateDatabaseReq;
import io.milvus.v2.service.database.response.DescribeDatabaseResp;
import io.milvus.v2.service.database.response.ListDatabasesResp;

import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;

import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Optional;
import java.util.UUID;

/**
 * Maps logical database names to owned UUID schemas inside one physical JDBC database.
 *
 * @since 0.1.0
 */
public final class DatabaseCatalog {
    private static final String NAME = "_og_milvus_databases";
    private static final String MARKER = "og_milvus:v1:catalog:databases";
    private static final String SCHEMA_MARKER = "og_milvus:v1:database:";
    private static final int REGISTRY_LOCK_KEY = 1330072907;
    private static final PersistentCatalog.DirectorySpec REGISTRY_DIRECTORY =
            new PersistentCatalog.DirectorySpec(
                    NAME,
                    MARKER,
                    "An unrelated table occupies the database registry name",
                    "Unknown database registry ownership or version");

    private final JdbcSession session;
    private final String root;

    /**
     * Captures the configured root schema as the namespace registry root.
     *
     * @param session the serialized connection owner
     */
    public DatabaseCatalog(JdbcSession session) {
        this.session = session;
        this.root = session.getSchema();
    }

    private String directory() {
        return PersistentCatalog.quote(root) + "." + PersistentCatalog.quote(NAME);
    }

    /**
     * Resolves a managed logical database using pure SELECT without DDL or write locks.
     *
     * @param sql the current SQL executor
     * @param database the explicit selected logical name
     * @return the validated owned physical schema
     * @throws SQLException if SQL validation fails
     */
    public String resolve(SqlContext sql, String database) throws SQLException {
        Checks.name(database);
        if ("default".equals(database)) {
            return root;
        }
        Checks.require(isRegistryPresent(sql), "Logical database does not exist");
        return validateResolvedSchema(sql, find(sql, database).orElse(""));
    }

    private static String schemaMarker(String physical) {
        return SCHEMA_MARKER + physical.substring("_og_db_".length());
    }

    private String validateResolvedSchema(SqlContext sql, String physical) throws SQLException {
        Checks.require(
                !physical.equals(root) && physical.matches("_og_db_[a-f0-9]{32}"), "Logical database does not exist");
        Optional<String> marker =
                sql.query(
                        "SELECT obj_description(oid,'pg_namespace') FROM pg_catalog.pg_namespace"
                                + " WHERE nspname=?",
                        rows ->
                                rows.next()
                                        ? Optional.ofNullable(rows.getString(1))
                                        : Optional.empty(),
                        Collections.singletonList(physical));
        Checks.require(
                marker.isPresent() && schemaMarker(physical).equals(marker.get()),
                "Logical database ownership does not match");
        return physical;
    }

    private Optional<String> find(SqlContext sql, String database) throws SQLException {
        return sql.query(
                "SELECT physical_schema FROM " + directory() + " WHERE name=?",
                rows -> rows.next() ? Optional.of(rows.getString(1)) : Optional.empty(),
                Collections.singletonList(database));
    }

    private Optional<String> findForUpdate(SqlContext sql, String database) throws SQLException {
        return sql.query(
                "SELECT physical_schema FROM " + directory() + " WHERE name=? FOR UPDATE",
                rows -> rows.next() ? Optional.of(rows.getString(1)) : Optional.empty(),
                Collections.singletonList(database));
    }

    private boolean isRegistryPresent(SqlContext sql) throws SQLException {
        return PersistentCatalog.probeDirectory(sql, root, REGISTRY_DIRECTORY);
    }

    private void lockRegistry(SqlContext sql) throws SQLException {
        sql.query(
                "SELECT pg_catalog.pg_advisory_xact_lock(?,pg_catalog.hashtext(?))",
                rows -> Boolean.TRUE,
                Arrays.asList(REGISTRY_LOCK_KEY, root));
    }

    private void ensureRegistry(SqlContext sql) throws SQLException {
        if (!isRegistryPresent(sql)) {
            sql.update(
                    "CREATE TABLE "
                            + directory()
                            + " (name TEXT PRIMARY KEY, physical_schema TEXT"
                            + " UNIQUE NOT NULL)");
            sql.update("COMMENT ON TABLE " + directory() + " IS '" + MARKER + "'");
        }
    }

    /**
     * Creates the UUID schema and registry row in one transaction.
     *
     * @param request the official database request with no server-specific properties
     */
    public void create(CreateDatabaseReq request) {
        Checks.name(request.getDatabaseName());
        Checks.require(
                !"default".equals(request.getDatabaseName()),
                "The default database already exists");
        Checks.require(
                request.getProperties() == null || request.getProperties().isEmpty(),
                "Database properties are not supported");
        session.run(
                sql -> {
                    lockRegistry(sql);
                    ensureRegistry(sql);
                    Checks.require(
                            !find(sql, request.getDatabaseName()).isPresent(),
                            "Logical database already exists");
                    String physical = "_og_db_" + UUID.randomUUID().toString().replace("-", "");
                    new PersistentCatalog(physical).lockNamespaceExclusive(sql);
                    sql.update("CREATE SCHEMA " + PersistentCatalog.quote(physical));
                    sql.update(
                            "COMMENT ON SCHEMA "
                                    + PersistentCatalog.quote(physical)
                                    + " IS '"
                                    + schemaMarker(physical)
                                    + "'");
                    sql.update(
                            "INSERT INTO "
                                    + directory()
                                    + " (name,physical_schema) VALUES (?,?)",
                            Arrays.asList(request.getDatabaseName(), physical));
                    return Boolean.TRUE;
                });
    }

    /**
     * Lists managed database names plus the reserved default namespace using pure SELECT.
     *
     * @return an independent official names response
     */
    public ListDatabasesResp list() {
        return session.run(
                sql -> {
                    if (!isRegistryPresent(sql)) {
                        return ListDatabasesResp.builder()
                                .databaseNames(new ArrayList<>(Collections.singletonList("default")))
                                .build();
                    }
                    List<String> names =
                            sql.query(
                                    "SELECT name FROM "
                                            + directory()
                                            + " ORDER BY name",
                                    rows -> {
                                        List<String> result = new ArrayList<>();
                                        result.add("default");
                                        while (rows.next()) {
                                            result.add(rows.getString(1));
                                        }
                                        return result;
                                    });
                    return ListDatabasesResp.builder().databaseNames(names).build();
                });
    }

    /**
     * Describes only fields that exist in the fixed official response DTO.
     *
     * @param database the managed database name
     * @return its name and an independent empty properties map
     */
    public DescribeDatabaseResp describe(String database) {
        return session.run(
                sql -> {
                    resolve(sql, database);
                    return DescribeDatabaseResp.builder().databaseName(database).build();
                });
    }

    /**
     * Removes an empty owned namespace without cascading through external objects.
     *
     * @param database the nondefault logical database name
     */
    public void drop(String database) {
        Checks.name(database);
        Checks.require(!"default".equals(database), "The default database cannot be dropped");
        session.run(
                sql -> {
                    lockRegistry(sql);
                    Checks.require(isRegistryPresent(sql), "Logical database does not exist");
                    String physical = validateResolvedSchema(sql, find(sql, database).orElse(""));
                    PersistentCatalog catalog = new PersistentCatalog(physical);
                    catalog.lockNamespaceExclusive(sql);
                    Checks.require(physical.equals(findForUpdate(sql, database).orElse("")),
                            "Database mapping changed");
                    catalog.dropEmptyDirectory(sql);
                    sql.update("DROP SCHEMA " + PersistentCatalog.quote(physical) + " RESTRICT");
                    sql.update(
                            "DELETE FROM " + directory() + " WHERE name=?",
                            Collections.singletonList(database));
                    return Boolean.TRUE;
                });
    }
}
