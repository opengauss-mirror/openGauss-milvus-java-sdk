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

package org.opengauss.milvus;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import io.milvus.v2.common.DataType;
import io.milvus.v2.exception.ErrorCode;
import io.milvus.v2.service.collection.request.CreateCollectionReq;

import org.junit.Test;
import org.opengauss.milvus.collection.AliasCatalog;
import org.opengauss.milvus.collection.CollectionOperations;
import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.database.DatabaseCatalog;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.CollectionDefinition;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Locale;

import javax.sql.DataSource;

/**
 * Offline unit tests for rootSchema configuration and pure-SELECT cold read catalog probing.
 *
 * @since 0.1.0
 */
public class LockMatrixAndRootSchemaTest {
    @Test
    public void rootSchemaConfigValidatesIdentifiersAndKeepsToStringRedacted() {
        JdbcConnectionConfig omitted = JdbcConnectionConfig.builder()
                .url("jdbc:opengauss://localhost:5432/demo")
                .build();
        assertEquals("milvus", omitted.getRootSchema());
        assertEquals("milvus", JdbcConnectionConfig.builder()
                .url("jdbc:opengauss://localhost:5432/bench-currentSchema=shadow").build().getRootSchema());
        JdbcConnectionConfig path = JdbcConnectionConfig.builder().url("jdbc:opengauss://localhost:5432/demo")
                .driverProperty("currentSchema", "app,public").build();
        org.junit.Assert.assertNull(path.getRootSchema());
        for (String option : Arrays.asList("-c search_path=tenant", "-csearch_path=tenant",
                "-c statement_timeout=1000 --search-path=tenant")) {
            JdbcConnectionConfig.Builder builder = JdbcConnectionConfig.builder().url(omitted.getUrl())
                    .driverProperty("options", option);
            org.junit.Assert.assertNull(builder.build().getRootSchema());
            assertEquals("explicit", builder.rootSchema("explicit").build().getRootSchema());
        }
        assertEquals("milvus", JdbcConnectionConfig.builder().url(omitted.getUrl())
                .driverProperty("options", "-c application_name=search_path=shadow").build().getRootSchema());

        String maxAscii = repeat('a', 63);
        for (String valid : Arrays.asList("ro_test", "_internal", "schema$1", "模式_1", maxAscii)) {
            JdbcConnectionConfig configured = JdbcConnectionConfig.builder()
                    .url("jdbc:opengauss://localhost:5432/demo")
                    .rootSchema(valid)
                    .build();
            assertEquals(valid, configured.getRootSchema());
            assertFalse(configured.toString().contains(valid));
        }

        String tooLongAscii = repeat('a', 64);
        String tooLongUtf8 = repeat('中', 22); // 66 UTF-8 bytes
        for (String invalid : Arrays.asList(
                "", " ", "ro test", "1leading", "bad-hyphen", "bad;sql",
                "bad\"quote", "bad.dot", "nul\0char", tooLongAscii, tooLongUtf8)) {
            assertThrows(
                    "Expected invalid rootSchema to be rejected: " + invalid,
                    IllegalArgumentException.class,
                    () -> JdbcConnectionConfig.builder()
                            .url("jdbc:opengauss://localhost:5432/demo")
                            .rootSchema(invalid)
                            .build());
        }
    }

    @Test
    public void explicitRootSchemaOverridesCurrentSchemaInSession() {
        DataSource base = ConnectionTest.source("explicit_root_schema");
        List<String> executedSql = new ArrayList<>();
        DataSource wrapped = spyDataSource(base, executedSql);
        try (JdbcSession session = TestConnections.session(wrapped, 5, "ro_custom_root")) {
            assertEquals("ro_custom_root", session.getSchema());
            assertFalse(executedSql.stream().anyMatch(sql -> sql.contains("current_schema")));
            DatabaseCatalog databases = new DatabaseCatalog(session);
            assertEquals(Collections.singletonList("default"), databases.list().getDatabaseNames());
            assertEquals("default", databases.describe("default").getDatabaseName());
        }
    }

    @Test
    public void coldReadsEmitNoLocksOrDdlAndDistinguishCatalogTables() {
        DataSource base = ConnectionTest.source("cold_read_matrix");
        List<String> executedSql = new ArrayList<>();
        DataSource wrapped = spyDataSource(base, executedSql);
        try (JdbcSession session = TestConnections.session(wrapped, 5, "ro_empty")) {
            DatabaseCatalog databases = new DatabaseCatalog(session);
            assertEquals(Collections.singletonList("default"), databases.list().getDatabaseNames());
            assertEquals("default", databases.describe("default").getDatabaseName());

            OpenGaussMilvusException missingDb = assertThrows(
                    OpenGaussMilvusException.class, () -> databases.describe("non_default"));
            assertEquals(ErrorCode.INVALID_PARAMS, missingDb.getErrorCode());
            assertEquals("Logical database does not exist", missingDb.getMessage());

            PersistentCatalog catalog = new PersistentCatalog(session);
            assertTrue(session.run(catalog::namesForRead).isEmpty());
            assertFalse(session.run(sql -> catalog.findForRead(sql, "missing_col")).isPresent());

            OpenGaussMilvusException missingCatalog = assertThrows(
                    OpenGaussMilvusException.class,
                    () -> session.run(sql -> catalog.requireForRead(sql, "any_col")));
            assertEquals(ErrorCode.INVALID_PARAMS, missingCatalog.getErrorCode());
            assertEquals("Collection catalog is not initialized", missingCatalog.getMessage());

            AliasCatalog aliases = catalog.aliases();
            assertFalse(session.run(sql -> aliases.target(sql, "any_alias")).isPresent());
            assertTrue(session.run(sql -> aliases.names(sql, "_og_data_0123456789abcdef0123456789abcdef")).isEmpty());

            for (String sql : executedSql) {
                String upper = sql.toUpperCase(Locale.ROOT);
                assertFalse("Read path must not acquire advisory locks: " + sql,
                        upper.contains("PG_ADVISORY_XACT_LOCK"));
                assertFalse("Read path must not execute LOCK TABLE: " + sql, upper.contains("LOCK TABLE"));
                assertFalse("Read path must not execute CREATE TABLE: " + sql, upper.contains("CREATE TABLE"));
                assertFalse("Read path must not execute FOR SHARE: " + sql, upper.contains("FOR SHARE"));
                assertFalse("Read path must not execute FOR UPDATE: " + sql, upper.contains("FOR UPDATE"));
            }
        }
    }

    @Test
    public void dropRequiresOwnedStorageAndSkipsMissingTables() {
        List<String> statements = new ArrayList<>();
        DataSource source = spyDataSource(ConnectionTest.source("drop_storage"), statements);
        try (JdbcSession session = TestConnections.session(source, 5, "PUBLIC")) {
            PersistentCatalog catalog = new PersistentCatalog(session);
            CollectionOperations operations = new CollectionOperations(session);
            CollectionDefinition collection = CollectionDefinition.fromRequest(CreateCollectionReq.builder()
                    .collectionName("items").dimension(2).idType(DataType.VarChar).maxLength(64).autoID(true).build());
            String table = catalog.table(collection);
            String comment = "COMMENT ON TABLE " + table + " IS 'og_milvus:v1:collection:"
                    + collection.getTableName().substring(9);
            session.run(sql -> {
                catalog.lockStructureForCreate(sql);
                catalog.add(sql, collection);
                return sql.update("CREATE TABLE " + table + " (id INT)");
            });
            for (String suffix : Arrays.asList(null, "_other", ":42x")) {
                if (suffix != null) {
                    session.run(sql -> sql.update(comment + suffix + "'"));
                }
                assertThrows(OpenGaussMilvusException.class, () -> operations.drop("items"));
                assertEquals(Collections.singletonList("items"), session.run(catalog::names));
                assertFalse(statements.stream().anyMatch(sql -> sql.startsWith("DROP TABLE")));
            }
            session.run(sql -> catalog.markStorageAndReadIdentity(sql, collection));
            assertTrue(statements.contains(comment + "'"));
            operations.drop("items");
            assertTrue(session.run(catalog::names).isEmpty());
            session.run(sql -> {
                catalog.add(sql, collection);
                sql.update("CREATE TABLE " + table + " (id INT)");
                return sql.update(comment + ":42'");
            });
            assertThrows(OpenGaussMilvusException.class, () -> operations.drop("items"));
            session.run(sql -> catalog.markStorageAndReadIdentity(sql, collection));
            operations.drop("items");
            assertTrue(session.run(catalog::names).isEmpty());
            session.run(sql -> {
                catalog.add(sql, collection);
                return null;
            });
            operations.drop("items");
            assertTrue(session.run(catalog::names).isEmpty());
            assertEquals(2L, statements.stream().filter(sql -> sql.startsWith("DROP TABLE")).count());
            assertFalse(statements.stream().anyMatch(sql -> sql.startsWith("DROP SEQUENCE")));
        }
    }

    private static DataSource spyDataSource(DataSource base, List<String> recordedSql) {
        return TestConnections.interceptDataSource(base,
                (raw, index) -> TestConnections.interceptConnection(raw, (conn, method, args) -> {
                    if ("prepareStatement".equals(method.getName()) && !args.isEmpty()
                            && args.get(0) instanceof String) {
                        String sql = (String) args.get(0);
                        recordedSql.add(sql);
                        return conn.prepareStatement(h2Sql(sql));
                    }
                    return TestConnections.DELEGATE;
                }));
    }

    private static String h2Sql(String sql) {
        String tables = " FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_SCHEMA=? AND TABLE_NAME=?";
        if (sql.contains("c.relkind, obj_description(c.oid,'pg_class')")) {
            return "SELECT 'r', REMARKS" + tables;
        }
        if (sql.contains("pg_advisory_xact_lock")) {
            return "SELECT ?, ?";
        }
        if (sql.startsWith("SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_class c")) {
            return "SELECT EXISTS(SELECT 1" + tables + ")";
        }
        if (sql.startsWith("LOCK TABLE ")) {
            return "UPDATE " + sql.split(" ")[2] + " SET id=id WHERE FALSE";
        }
        if (sql.startsWith("SELECT attname,pg_catalog.format_type")) {
            return "SELECT * FROM (VALUES ('_og_row_id','bigint',true),('_og_deleted','boolean',true),"
                    + "('_og_dynamic','jsonb',true),('_og_partition','text',true),"
                    + "('f100','text',true),('f101','vector(2)',true)) WHERE ? IS NOT NULL";
        }
        if (sql.contains("pg_catalog.pg_class s JOIN pg_catalog.pg_depend")) {
            return "SELECT ? IS NOT NULL AND ? IS NOT NULL AND ? IS NOT NULL AND ? IS NOT NULL";
        }
        if (sql.startsWith("SELECT oid::bigint")) {
            return sql.contains("obj_description")
                    ? "SELECT 99 FROM INFORMATION_SCHEMA.TABLES WHERE ? IS NOT NULL AND REMARKS=?"
                    : "SELECT 99 WHERE ? IS NOT NULL";
        }
        if (sql.contains("pg_catalog.obj_description(c.oid,'pg_class')")) {
            return "SELECT REMARKS" + tables;
        }
        return sql.contains("pg_catalog.pg_depend") ? "SELECT FALSE WHERE ? IS NOT NULL" : sql;
    }

    private static String repeat(char ch, int count) {
        char[] chars = new char[count];
        Arrays.fill(chars, ch);
        return new String(chars);
    }
}
