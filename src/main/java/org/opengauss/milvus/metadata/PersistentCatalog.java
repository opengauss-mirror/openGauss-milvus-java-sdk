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

package org.opengauss.milvus.metadata;

import org.opengauss.milvus.collection.AliasCatalog;
import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;

import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Optional;
import java.util.function.Supplier;


/**
 * Persistent logical namespace owned by this adapter.
 *
 * @since 0.1.0
 */
public final class PersistentCatalog {
    private static final String NAME = "_og_milvus_collections";
    private static final String MARKER = "og_milvus:v1:catalog:collections";
    private static final String STORAGE_MARKER = "og_milvus:v1:collection:";
    private static final int NAMESPACE_LOCK_KEY = 1330072906;
    private static final int STRUCTURE_LOCK_KEY = 1330072908;
    private static final DirectorySpec COLLECTION_DIRECTORY = new DirectorySpec(
            NAME,
            MARKER,
            "An unrelated table occupies the Java catalog name",
            "Unknown Java catalog version or ownership");

    private final Supplier<String> schema;

    /**
     * Binds metadata to the connection schema.
     *
     * @param schema the initial JDBC schema namespace
     */
    public PersistentCatalog(String schema) {
        Checks.require(schema != null && !schema.isEmpty(), "A current JDBC schema is required");
        this.schema = () -> schema;
    }

    /**
     * Resolves the schema only after the owning transaction has frozen its logical route.
     *
     * @param session the owning serialized session
     */
    public PersistentCatalog(JdbcSession session) {
        this.schema = session::getSchema;
    }

    /**
     * Quotes database identifiers independently of logical collection names.
     *
     * @param identifier the SQL identifier quoted as one component
     * @return the quoted single SQL identifier
     */
    public static String quote(String identifier) {
        return "\"" + identifier.replace("\"", "\"\"") + "\"";
    }

    /**
     * Returns the request's frozen physical namespace for bound catalog inspection.
     *
     * @return the validated schema name
     */
    public String getNamespace() {
        return schema.get();
    }

    /**
     * Qualifies an adapter-owned physical table in the connection's initial schema.
     *
     * @param collection the validated persistent collection definition
     * @return the qualified internal storage table
     */
    public String table(CollectionDefinition collection) {
        return quote(schema.get()) + "." + quote(collection.getTableName());
    }

    /**
     * Qualifies a validated opaque relation identity within the frozen namespace.
     *
     * @param name the adapter-owned physical identity
     * @return the safely quoted qualified identity
     */
    public String relation(String name) {
        return quote(schema.get()) + "." + quote(name);
    }

    private String directory() {
        return quote(schema.get()) + "." + quote(NAME);
    }

    /**
     * Acquires the logical-database shared advisory lock to prevent concurrent database drops
     * without blocking concurrent reads or writes on other collections.
     *
     * @param sql the bound SQL executor for the current transaction
     * @throws SQLException if the advisory lock cannot be acquired
     */
    public void lockNamespaceShared(SqlContext sql) throws SQLException {
        advisoryLock(sql, "pg_advisory_xact_lock_shared", NAMESPACE_LOCK_KEY);
    }

    /**
     * Acquires the logical-database exclusive advisory lock for database removal.
     *
     * @param sql the bound SQL executor for the current transaction
     * @throws SQLException if the advisory lock cannot be acquired
     */
    public void lockNamespaceExclusive(SqlContext sql) throws SQLException {
        advisoryLock(sql, "pg_advisory_xact_lock", NAMESPACE_LOCK_KEY);
    }

    private void lockStructureExclusive(SqlContext sql) throws SQLException {
        advisoryLock(sql, "pg_advisory_xact_lock", STRUCTURE_LOCK_KEY);
    }

    private void advisoryLock(SqlContext sql, String functionName, int key) throws SQLException {
        sql.query(
                "SELECT pg_catalog." + functionName + "(?, pg_catalog.hashtext(?))",
                rows -> null,
                Arrays.asList(key, schema.get()));
    }

    /**
     * Serializes namespace-level collection creation and lazily initializes the catalog table.
     *
     * @param sql the bound SQL executor for the current transaction
     * @throws SQLException if locking or catalog creation fails
     */
    public void lockStructureForCreate(SqlContext sql) throws SQLException {
        lockNamespaceShared(sql);
        lockStructureExclusive(sql);
        initialize(sql);
    }

    /**
     * Serializes namespace-level collection/alias mutations without creating an absent catalog.
     *
     * @param sql the bound SQL executor for the current transaction
     * @return whether the owned collection catalog table exists
     * @throws SQLException if locking or catalog inspection fails
     */
    public boolean lockStructureIfPresent(SqlContext sql) throws SQLException {
        lockNamespaceShared(sql);
        lockStructureExclusive(sql);
        return isDirectoryPresent(sql);
    }

    /**
     * Probes metadata table presence and ownership using only pure SELECT against pg_catalog.
     *
     * @param sql the current transaction executor
     * @param namespace the caller's frozen namespace
     * @param spec the directory relation name, ownership marker, and validation messages
     * @return whether the owned catalog table exists
     * @throws SQLException if the catalog query fails
     */
    public static boolean probeDirectory(
            SqlContext sql, String namespace, DirectorySpec spec) throws SQLException {
        return sql.query(
                "SELECT c.relkind, obj_description(c.oid,'pg_class') FROM pg_catalog.pg_class c"
                        + " JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace"
                        + " WHERE n.nspname=? AND c.relname=?",
                rows -> {
                    if (!rows.next()) {
                        return Boolean.FALSE;
                    }
                    String kind = rows.getString(1);
                    String comment = rows.getString(2);
                    if (comment == null) {
                        Checks.require(false, spec.unmarkedMessage);
                    }
                    Checks.require("r".equals(kind) && spec.marker.equals(comment),
                            spec.unknownMessage);
                    return Boolean.TRUE;
                },
                Arrays.asList(namespace, spec.name));
    }

    /**
     * Reports whether the owned collection catalog table exists in the frozen namespace.
     *
     * @param sql the current transaction executor
     * @return whether the collection catalog table exists and is owned by this adapter
     * @throws SQLException if catalog inspection fails
     */
    public boolean isDirectoryPresent(SqlContext sql) throws SQLException {
        return probeDirectory(sql, schema.get(), COLLECTION_DIRECTORY);
    }

    private void requireDirectoryPresent(SqlContext sql) throws SQLException {
        Checks.require(isDirectoryPresent(sql), "Collection catalog is not initialized");
    }

    private void initialize(SqlContext sql) throws SQLException {
        if (!isDirectoryPresent(sql)) {
            sql.update(
                    "CREATE TABLE "
                            + directory()
                            + " (name TEXT PRIMARY KEY, physical_name TEXT NOT NULL UNIQUE, "
                            + "definition TEXT NOT"
                            + " NULL, loaded BOOLEAN NOT NULL DEFAULT false, indexes TEXT NOT NULL"
                            + " DEFAULT '{}')");
            sql.update("COMMENT ON TABLE " + directory() + " IS '" + MARKER + "'");
        }
    }

    /**
     * Lists logical collection names on a pure-read path without DDL or locks.
     *
     * @param sql the bound SQL executor for the current transaction
     * @return registered logical collection names, or an empty list if catalog is uninitialized
     * @throws SQLException if the catalog query fails
     */
    public List<String> namesForRead(SqlContext sql) throws SQLException {
        if (!isDirectoryPresent(sql)) {
            return new ArrayList<>();
        }
        return names(sql);
    }

    /**
     * Resolves a collection or alias on a pure-read path, returning empty when uninitialized.
     *
     * @param sql the bound SQL executor for the current transaction
     * @param name the collection or alias name
     * @return the collection definition when present
     * @throws SQLException if the catalog query fails
     */
    public Optional<CollectionDefinition> findForRead(SqlContext sql, String name)
            throws SQLException {
        if (!isDirectoryPresent(sql)) {
            return Optional.empty();
        }
        return find(sql, name);
    }

    /**
     * Resolves a required collection or alias on a pure-read path with zero advisory or write locks.
     *
     * @param sql the bound SQL executor for the current transaction
     * @param name the collection or alias name
     * @return the validated registered collection definition
     * @throws SQLException if the catalog query fails
     */
    public CollectionDefinition requireForRead(SqlContext sql, String name) throws SQLException {
        requireDirectoryPresent(sql);
        return require(sql, name);
    }

    /**
     * Resolves a required alias on a pure-read path with zero advisory or write locks.
     *
     * @param sql the bound SQL executor for the current transaction
     * @param alias the logical alias name
     * @return the validated collection definition
     * @throws SQLException if the catalog query fails
     */
    public CollectionDefinition requireAliasForRead(SqlContext sql, String alias)
            throws SQLException {
        requireDirectoryPresent(sql);
        return requireAlias(sql, alias);
    }

    /**
     * Acquires the DB-level shared advisory lock and reads the collection definition without
     * taking catalog write locks, for data-plane writes and ANALYZE guards.
     *
     * @param sql the current transaction executor
     * @param name the collection or alias name
     * @return the required collection definition
     * @throws SQLException if locking or resolution fails
     */
    public CollectionDefinition lockSharedAndRequireForWrite(SqlContext sql, String name)
            throws SQLException {
        lockNamespaceShared(sql);
        return requireForRead(sql, name);
    }

    /**
     * Re-reads the collection definition after acquiring its storage lock and verifies that
     * the logical name still resolves to the same physical storage table.
     *
     * @param sql the current transaction executor holding the storage table lock
     * @param name the collection or alias name requested by the caller
     * @param locked the pre-lock definition whose physical table was just locked
     * @return the latest post-lock collection definition for that physical table
     * @throws SQLException if the catalog lookup fails
     */
    public CollectionDefinition refreshLockedForWrite(
            SqlContext sql, String name, CollectionDefinition locked) throws SQLException {
        CollectionDefinition current = require(sql, name);
        Checks.require(
                locked.getTableName().equals(current.getTableName()),
                "Collection storage identity changed while acquiring write lock");
        return current;
    }

    /**
     * Acquires the DB-level shared advisory lock and locks the collection's catalog row FOR UPDATE
     * before collection-scoped DDL or metadata updates.
     *
     * @param sql the current transaction executor
     * @param name the collection or alias name
     * @return the required collection definition locked FOR UPDATE
     * @throws SQLException if locking or resolution fails
     */
    public CollectionDefinition lockSharedAndRequireForUpdate(SqlContext sql, String name)
            throws SQLException {
        lockStructureIfPresent(sql);
        return requireForUpdate(sql, name);
    }

    /**
     * Resolves a collection or alias and locks its catalog row FOR UPDATE.
     *
     * @param sql the bound SQL executor for the current transaction
     * @param name the collection or alias name
     * @return the registered collection definition when present
     * @throws SQLException if the lookup fails
     */
    public Optional<CollectionDefinition> findForUpdate(SqlContext sql, String name)
            throws SQLException {
        return find(sql, name, true);
    }

    /**
     * Requires an existing collection or alias and locks its catalog row FOR UPDATE.
     *
     * @param sql the bound SQL executor for the current transaction
     * @param name the collection or alias name
     * @return the validated collection definition locked FOR UPDATE
     * @throws SQLException if the lookup fails
     */
    public CollectionDefinition requireForUpdate(SqlContext sql, String name) throws SQLException {
        requireDirectoryPresent(sql);
        Optional<CollectionDefinition> result = findForUpdate(sql, name);
        Checks.require(result.isPresent(), "Collection does not exist");
        return result.get();
    }

    /**
     * Returns validated metadata without adopting ordinary database tables.
     *
     * @param sql the bound SQL executor for the current transaction
     * @param name the logical resource name or configuration key
     * @return the registered collection definition when present
     * @throws SQLException if the underlying operation cannot complete
     */
    public Optional<CollectionDefinition> find(SqlContext sql, String name) throws SQLException {
        return find(sql, name, false);
    }

    private Optional<CollectionDefinition> find(SqlContext sql, String name, boolean isForUpdate)
            throws SQLException {
        Optional<CollectionDefinition> direct = findCanonical(sql, name, isForUpdate);
        if (direct.isPresent()) {
            return direct;
        }
        Optional<String> target = aliases().target(sql, name);
        return target.isPresent()
                ? Optional.of(requireAliasTarget(sql, target.get(), isForUpdate))
                : Optional.empty();
    }

    /**
     * Resolves a required alias, retaining canonical lookup precedence after its existence check.
     *
     * @param sql the executor while the collection catalog is present
     * @param alias the logical alias name
     * @return the validated collection definition
     * @throws SQLException if the lookup fails
     */
    public CollectionDefinition requireAlias(SqlContext sql, String alias) throws SQLException {
        Optional<String> target = aliases().target(sql, alias);
        Checks.require(target.isPresent(), "Alias does not exist");
        Optional<CollectionDefinition> direct = findCanonical(sql, alias, false);
        return direct.isPresent() ? direct.get() : requireAliasTarget(sql, target.get(), false);
    }

    private Optional<CollectionDefinition> findCanonical(
            SqlContext sql, String name, boolean isForUpdate) throws SQLException {
        String lockClause = isForUpdate ? " FOR UPDATE" : "";
        return sql.query(
                "SELECT definition,physical_name,name,loaded FROM " + directory() + " WHERE name=?" + lockClause,
                rows -> rows.next()
                        ? Optional.of(CollectionDefinition.fromCatalog(rows))
                        : Optional.empty(),
                Collections.singletonList(name));
    }

    private CollectionDefinition requireAliasTarget(
            SqlContext sql, String table, boolean isForUpdate) throws SQLException {
        String lockClause = isForUpdate ? " FOR UPDATE" : "";
        return sql.query(
                "SELECT definition,physical_name,name,loaded FROM " + directory()
                        + " WHERE physical_name=?" + lockClause,
                rows -> {
                    Checks.require(rows.next(), "Alias target no longer exists");
                    CollectionDefinition value = CollectionDefinition.fromCatalog(rows);
                    Checks.require(!rows.next(), "Alias target identity is ambiguous");
                    return value;
                },
                Collections.singletonList(table));
    }

    /**
     * Shares the collection transaction and name lock with its alias directory.
     *
     * @return the alias directory in this frozen namespace
     */
    public AliasCatalog aliases() {
        return new AliasCatalog(schema);
    }

    /**
     * Changes the logical name while preserving physical identity, index and loaded state.
     *
     * @param sql the executor while the collection catalog lock is held
     * @param collection the existing canonical collection
     * @param name the validated new logical name
     * @throws SQLException when the atomic directory update fails
     */
    public void rename(SqlContext sql, CollectionDefinition collection, String name)
            throws SQLException {
        CollectionDefinition updated = collection.withName(name);
        sql.update(
                "UPDATE "
                        + directory()
                        + " SET name=?, definition=? WHERE name=?",
                Arrays.asList(name, updated.toJson(), collection.getName()));
    }

    /**
     * Serializes row mutations against external SQL writes within the current transaction.
     *
     * @param sql the current transaction executor
     * @param collection the managed physical identity
     * @throws SQLException if the lock cannot be acquired
     */
    public void lockRows(SqlContext sql, CollectionDefinition collection) throws SQLException {
        lockStorage(sql, collection, "SHARE ROW EXCLUSIVE");
    }

    /**
     * Acquires row-write table lock before insertion while allowing other ordinary row writes.
     *
     * @param sql the current transaction executor
     * @param collection the managed collection
     * @throws SQLException if the lock cannot be acquired
     */
    public void lockForInsert(SqlContext sql, CollectionDefinition collection) throws SQLException {
        lockStorage(sql, collection, "ROW EXCLUSIVE");
    }

    /**
     * Locks collection storage for reading within the current transaction.
     *
     * @param sql the current transaction executor
     * @param collection the managed collection
     * @throws SQLException if the lock cannot be acquired
     */
    public void lockStorageForRead(SqlContext sql, CollectionDefinition collection)
            throws SQLException {
        lockStorage(sql, collection, "ACCESS SHARE");
    }

    /**
     * Locks collection storage for reading and returns its verified physical OID.
     *
     * @param sql the current transaction executor
     * @param collection the managed collection
     * @return the owned table OID
     * @throws SQLException if the lock or OID lookup fails
     */
    public long lockStorageForReadAndReadIdentity(SqlContext sql, CollectionDefinition collection)
            throws SQLException {
        return lockStorageAndReadIdentity(sql, collection, "ACCESS SHARE");
    }

    /**
     * Prevents concurrent replacement or alteration before a managed storage DDL operation.
     *
     * @param sql the current transaction executor
     * @param collection the managed collection
     * @throws SQLException if the lock cannot be acquired
     */
    public void lockStorageForDdl(SqlContext sql, CollectionDefinition collection)
            throws SQLException {
        lockStorageForDdlAndReadIdentity(sql, collection);
    }

    /**
     * Locks storage and verifies its ownership before removal.
     *
     * @param sql the current transaction executor
     * @param collection the registered collection
     * @throws SQLException if storage cannot be locked or inspected
     */
    public void lockStorageForDrop(SqlContext sql, CollectionDefinition collection) throws SQLException {
        lockStorageForDdl(sql, collection);
        if (collection.primary().isAutoId()) {
            verifySequence(sql, collection);
        }
    }

    private void verifySequence(SqlContext sql, CollectionDefinition collection) throws SQLException {
        String sequence = relation(collection.getTableName() + "_auto");
        boolean owned = sql.query(
                "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_class s JOIN pg_catalog.pg_depend d"
                        + " ON d.classid='pg_catalog.pg_class'::regclass AND d.objid=s.oid"
                        + " JOIN pg_catalog.pg_attribute a ON a.attrelid=d.refobjid AND a.attnum=d.refobjsubid"
                        + " WHERE s.oid=?::regclass AND s.relkind IN ('S','L','z','Z') AND d.deptype='a'"
                        + " AND d.refclassid='pg_catalog.pg_class'::regclass AND d.refobjid=?::regclass"
                        + " AND a.attname=? AND pg_catalog.obj_description(s.oid,'pg_class')=?"
                        + " AND NOT EXISTS (SELECT 1 FROM pg_catalog.pg_depend e WHERE e.refobjid=s.oid"
                        + " AND e.refclassid='pg_catalog.pg_class'::regclass AND e.deptype<>'i'))",
                rows -> rows.next() && rows.getBoolean(1),
                Arrays.asList(sequence, table(collection), collection.primary().column(),
                        "og_milvus:v1:auto_id:" + collection.getTableName().substring(9)));
        Checks.require(owned, "AutoID sequence ownership or dependencies changed");
    }

    private void verifyColumns(SqlContext sql, CollectionDefinition collection, long oid) throws SQLException {
        java.util.Map<String, String> expected = new java.util.HashMap<>();
        expected.put("_og_row_id", "bigint!");
        expected.put("_og_deleted", "boolean!");
        expected.put("_og_partition", "text!");
        expected.put("_og_dynamic", "jsonb!");
        for (org.opengauss.milvus.schema.FieldDefinition field : collection.storageFields()) {
            String required = field.isNullable() ? "" : "!";
            expected.put(field.column(), normalized(field.sqlType()) + required);
            expected.put(field.searchColumn(), normalized(field.searchSqlType()) + required);
        }
        sql.query("SELECT attname,pg_catalog.format_type(atttypid,atttypmod),attnotnull"
                        + " FROM pg_catalog.pg_attribute WHERE attrelid=?::bigint::oid"
                        + " AND attnum>0 AND NOT attisdropped",
                rows -> {
                    while (rows.next()) {
                        String actual = normalized(rows.getString(2)) + (rows.getBoolean(3) ? "!" : "");
                        Checks.require(actual.equals(expected.remove(rows.getString(1))),
                                "Managed collection storage column changed");
                    }
                    Checks.require(expected.isEmpty(), "Managed collection storage column is missing");
                    return null;
                }, Collections.singletonList(oid));
    }

    private static String normalized(String type) {
        return type.toLowerCase(java.util.Locale.ROOT).replace("pg_catalog.", "");
    }

    long lockStorageForDdlAndReadIdentity(SqlContext sql, CollectionDefinition collection)
            throws SQLException {
        long oid = lockStorageAndReadIdentity(sql, collection, "ACCESS EXCLUSIVE");
        verifyColumns(sql, collection, oid);
        return oid;
    }

    /**
     * Marks storage created in the current transaction and returns its physical identity.
     *
     * @param sql the current transaction executor
     * @param collection the newly created definition
     * @return the owned table OID
     * @throws SQLException if the marker cannot be written
     */
    public long markStorageAndReadIdentity(SqlContext sql, CollectionDefinition collection)
            throws SQLException {
        String relation = table(collection);
        long oid =
                sql.query(
                        "SELECT oid::bigint FROM pg_catalog.pg_class WHERE oid=?::regclass",
                        rows -> rows.next() ? rows.getLong(1) : 0L,
                        Collections.singletonList(relation));
        Checks.require(oid > 0L, "Managed collection storage identity is missing");
        sql.update(
                "COMMENT ON TABLE " + relation + " IS '"
                        + STORAGE_MARKER + collection.getTableName().substring(9) + "'");
        return oid;
    }

    /**
     * Requires the same registered name and physical relation in a later create step,
     * locking the catalog row FOR UPDATE before locking physical storage.
     *
     * @param sql the current transaction executor with the shared DB advisory lock held
     * @param created the definition used to create the base relation
     * @param oid the OID committed by the base creation
     * @param isDdl whether the following step may perform DDL
     * @return the current definition of the verified collection
     * @throws SQLException if the current storage cannot be locked or inspected
     */
    public CollectionDefinition requireCreatedForUpdate(
            SqlContext sql, CollectionDefinition created, long oid, boolean isDdl) throws SQLException {
        CollectionDefinition current = requireForUpdate(sql, created.getName());
        Checks.require(created.getName().equals(current.getName())
                        && created.getTableName().equals(current.getTableName()),
                "Collection identity changed after creating its storage");
        long actual = lockStorageAndReadIdentity(sql, current, isDdl ? "ACCESS EXCLUSIVE" : "ACCESS SHARE");
        Checks.require(actual == oid, "Collection identity changed after creating its storage");
        return current;
    }

    /**
     * Reports whether an unqualified relation currently exists in the frozen namespace.
     *
     * @param sql the current transaction executor
     * @param name the unqualified relation name
     * @return whether the relation exists in pg_class
     * @throws SQLException if catalog lookup fails
     */
    public boolean hasRelation(SqlContext sql, String name) throws SQLException {
        return sql.query(
                "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_class c"
                        + " JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace"
                        + " WHERE n.nspname=? AND c.relname=?)",
                rows -> rows.next() && rows.getBoolean(1),
                Arrays.asList(schema.get(), name));
    }

    private void lockStorage(SqlContext sql, CollectionDefinition collection, String mode)
            throws SQLException {
        lockStorageAndReadIdentity(sql, collection, mode);
    }

    private long lockStorageAndReadIdentity(SqlContext sql, CollectionDefinition collection, String mode)
            throws SQLException {
        String relation = table(collection);
        sql.update("LOCK TABLE " + relation + " IN " + mode + " MODE");
        long identity =
                sql.query(
                        "SELECT oid::bigint FROM pg_catalog.pg_class WHERE oid=?::regclass"
                                + " AND relkind='r' AND pg_catalog.obj_description(oid,'pg_class')=?",
                        rows -> rows.next() ? rows.getLong(1) : 0L,
                        Arrays.asList(relation, STORAGE_MARKER + collection.getTableName().substring(9)));
        Checks.require(identity > 0L, "Managed collection storage identity is missing");
        return identity;
    }

    /**
     * Requires an existing logical collection.
     *
     * @param sql the bound SQL executor for the current transaction
     * @param name the logical resource name or configuration key
     * @return the validated registered collection definition
     * @throws SQLException if the underlying operation cannot complete
     */
    public CollectionDefinition require(SqlContext sql, String name) throws SQLException {
        Optional<CollectionDefinition> result = find(sql, name);
        Checks.require(result.isPresent(), "Collection does not exist");
        return result.get();
    }

    /**
     * Persists the definition in the same transaction as its physical DDL.
     *
     * @param sql the bound SQL executor for the current transaction
     * @param collection the validated persistent collection definition
     * @throws SQLException if the underlying operation cannot complete
     */
    public void add(SqlContext sql, CollectionDefinition collection) throws SQLException {
        sql.update(
                "INSERT INTO " + directory() + " (name, physical_name, definition) VALUES (?, ?, ?)",
                Arrays.asList(collection.getName(), collection.getTableName(), collection.toJson()));
    }

    /**
     * Persists an evolved definition in the same transaction as field DDL and backfill.
     *
     * @param sql the executor while the collection catalog lock is held
     * @param collection the evolved canonical definition
     * @throws SQLException when the existing collection cannot be updated
     */
    public void replace(SqlContext sql, CollectionDefinition collection) throws SQLException {
        int changed =
                sql.update(
                        "UPDATE " + directory() + " SET definition=?, loaded=? WHERE name=?",
                        Arrays.asList(collection.toJson(), collection.partitionNames().stream()
                                .anyMatch(collection::partitionLoaded), collection.getName()));
        Checks.require(changed == 1, "Collection definition disappeared during schema change");
    }

    /**
     * Lists logical names, never arbitrary schema tables.
     *
     * @param sql the bound SQL executor for the current transaction
     * @return the registered logical collection names
     * @throws SQLException if the underlying operation cannot complete
     */
    public List<String> names(SqlContext sql) throws SQLException {
        return sql.query(
                "SELECT name FROM " + directory() + " ORDER BY name",
                rows -> {
                    List<String> names = new ArrayList<>();
                    while (rows.next()) {
                        names.add(rows.getString(1));
                    }
                    return names;
                });
    }

    /**
     * Drops only a validated empty catalog, with external dependencies left protected.
     * Caller must already hold the exclusive namespace advisory lock.
     *
     * @param sql the current transaction executor
     * @throws SQLException if catalog removal fails
     */
    public void dropEmptyDirectory(SqlContext sql) throws SQLException {
        boolean hasCollections = isDirectoryPresent(sql);
        if (hasCollections) {
            Checks.require(names(sql).isEmpty(), "Logical database is not empty");
        }
        aliases().dropEmptyDirectory(sql);
        if (hasCollections) {
            sql.update("DROP TABLE " + directory() + " RESTRICT");
        }
    }

    /**
     * Removes catalog metadata after the physical table has been dropped.
     *
     * @param sql the bound SQL executor for the current transaction
     * @param name the logical resource name or configuration key
     * @throws SQLException if the underlying operation cannot complete
     */
    public void remove(SqlContext sql, String name) throws SQLException {
        sql.update(
                "DELETE FROM " + directory() + " WHERE name=?",
                Collections.singletonList(name));
    }

    /**
     * Reads exact-index metadata while the caller owns the catalog lock.
     *
     * @param sql the bound SQL executor for the current transaction
     * @param name the logical resource name or configuration key
     * @return the persisted index definition text
     * @throws SQLException if the underlying operation cannot complete
     */
    public String indexes(SqlContext sql, String name) throws SQLException {
        return sql.query(
                "SELECT indexes FROM " + directory() + " WHERE name=?",
                rows -> {
                    rows.next();
                    return rows.getString(1);
                },
                Collections.singletonList(name));
    }

    /**
     * Updates exact-index metadata atomically.
     *
     * @param sql the bound SQL executor for the current transaction
     * @param name the logical resource name or configuration key
     * @param value the value to validate or convert
     * @throws SQLException if the underlying operation cannot complete
     */
    public void indexes(SqlContext sql, String name, String value) throws SQLException {
        sql.update(
                "UPDATE " + directory() + " SET indexes=? WHERE name=?",
                Arrays.asList(value, name));
    }

    /**
     * Reads persisted logical load state.
     *
     * @param sql the bound SQL executor for the current transaction
     * @param name the logical resource name or configuration key
     * @return whether logical reads are enabled
     * @throws SQLException if the underlying operation cannot complete
     */
    public boolean loaded(SqlContext sql, String name) throws SQLException {
        return sql.query(
                "SELECT loaded FROM " + directory() + " WHERE name=?",
                rows -> {
                    rows.next();
                    return rows.getBoolean(1);
                },
                Collections.singletonList(name));
    }

    /**
     * Updates logical load state without altering the database buffer manager.
     *
     * @param sql the bound SQL executor for the current transaction
     * @param name the logical resource name or configuration key
     * @param isLoaded whether logical reads are enabled
     * @throws SQLException if the underlying operation cannot complete
     */
    public void loaded(SqlContext sql, String name, boolean isLoaded) throws SQLException {
        sql.update(
                "UPDATE " + directory() + " SET loaded=? WHERE name=?",
                Arrays.asList(isLoaded, name));
    }

    /**
     * Rejects external views and materialized views before dropping a locked managed relation,
     * because openGauss view decoupling allows DROP TABLE RESTRICT to invalidate views silently.
     *
     * @param sql the owning transaction executor
     * @param relation the already quoted, schema-qualified managed relation
     * @throws SQLException with dependency SQLSTATE when an external view references the relation
     */
    public void checkDrop(SqlContext sql, String relation) throws SQLException {
        boolean hasExternalView = sql.query(
                "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_depend d"
                        + " JOIN pg_catalog.pg_rewrite r ON r.oid=d.objid"
                        + " JOIN pg_catalog.pg_class v ON v.oid=r.ev_class"
                        + " WHERE d.classid='pg_catalog.pg_rewrite'::regclass"
                        + " AND d.refclassid='pg_catalog.pg_class'::regclass"
                        + " AND d.refobjid=?::regclass AND d.deptype='n'"
                        + " AND v.oid<>d.refobjid AND v.relkind IN ('v','m'))",
                rows -> rows.next() && rows.getBoolean(1),
                Collections.singletonList(relation));
        if (hasExternalView) {
            throw new SQLException("External views prevent managed relation removal", "2BP01");
        }
    }

    /**
     * Describes an internal catalog relation and its ownership validation messages.
     *
     * @since 0.1.0
     */
    public static final class DirectorySpec {
        private final String name;
        private final String marker;
        private final String unmarkedMessage;
        private final String unknownMessage;

        /**
         * Creates an immutable internal directory probe specification.
         *
         * @param name the unqualified directory relation name
         * @param marker the expected ownership marker
         * @param unmarkedMessage error message when an unmarked relation occupies the name
         * @param unknownMessage error message when relkind or ownership marker differs
         */
        public DirectorySpec(
                String name, String marker, String unmarkedMessage, String unknownMessage) {
            this.name = name;
            this.marker = marker;
            this.unmarkedMessage = unmarkedMessage;
            this.unknownMessage = unknownMessage;
        }
    }
}
