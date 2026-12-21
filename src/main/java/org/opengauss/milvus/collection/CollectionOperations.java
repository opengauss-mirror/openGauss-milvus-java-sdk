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

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.response.DescribeCollectionResp;

import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.connection.JdbcDiagnostics;
import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.connection.JdbcSession.UtilityLease;
import org.opengauss.milvus.index.IndexOperations;
import org.opengauss.milvus.index.IndexSet;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.FieldDefinition;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;

/**
 * Transactional collection lifecycle backed by persistent adapter metadata.
 *
 * @since 0.1.0
 */
public final class CollectionOperations {
    private final JdbcSession session;
    private final PersistentCatalog catalog;
    private final org.opengauss.milvus.WriteOptions writeOptions;

    /**
     * Binds collection operations to an owned session.
     *
     * @param session the owned serialized JDBC session
     */
    public CollectionOperations(JdbcSession session) {
        this(session, org.opengauss.milvus.WriteOptions.DEFAULT);
    }

    /**
     * Applies the client's fillfactor to newly allocated storage.
     *
     * @param session the owned serialized JDBC session
     * @param writeOptions the options for new storage and batch transfer
     */
    public CollectionOperations(JdbcSession session, org.opengauss.milvus.WriteOptions writeOptions) {
        this.session = session;
        this.writeOptions = writeOptions;
        catalog = new PersistentCatalog(session);
    }

    /**
     * Creates base storage, initial indexes and automatic load in independent transactions.
     *
     * @param request the official request and its explicitly supported options
     */
    public void create(CreateCollectionReq request) {
        Checks.database(request.getDatabaseName());
        CollectionDefinition definition =
                CollectionDefinition.fromRequest(request).withPartitions(false);
        definition.validateForNewStorage();
        IndexSet indexes = IndexSet.initial(request, definition);
        long identity = session.run(
                sql -> {
                    catalog.lockStructureForCreate(sql);
                    Checks.require(
                            !catalog.find(sql, definition.getName()).isPresent(),
                            "Collection already exists");
                    long oid = createValidatedStorage(sql, definition);
                    catalog.add(sql, definition);
                    return oid;
                });
        if (!indexes.isEmpty()) {
            IndexOperations operations = new IndexOperations(session);
            operations.createInitial(definition, identity, indexes);
            if (indexes.coversVectorFields(definition)) {
                operations.loadCreated(definition, identity);
            }
        }
    }

    private long createValidatedStorage(
            org.opengauss.milvus.connection.SqlContext sql, CollectionDefinition definition)
            throws java.sql.SQLException {
        createStorage(sql, definition);
        return catalog.markStorageAndReadIdentity(sql, definition);
    }

    private String storageColumn(FieldDefinition field) {
        String column =
                ", "
                        + PersistentCatalog.quote(field.column())
                        + " "
                        + field.sqlType()
                        + (field.isNullable() ? "" : " NOT NULL");
        if (field.getType() == DataType.SparseFloatVector) {
            return column
                    + ", "
                    + PersistentCatalog.quote(field.searchColumn())
                    + " "
                    + field.searchSqlType()
                    + (field.isNullable() ? "" : " NOT NULL");
        }
        return column;
    }

    /**
     * Confirms already-committed writes without changing collection load state.
     *
     * @param names the explicit managed collection names
     */
    public void flush(List<String> names) {
        Checks.require(
                names != null && !names.isEmpty() && names.size() <= 1000,
                "Flush requires 1..1000 explicit collection names");
        List<String> selected = new ArrayList<>(names);
        for (String name : selected) {
            Checks.name(name);
        }
        session.run(
                sql -> {
                    java.util.Map<String, CollectionDefinition> targets = new java.util.TreeMap<>();
                    for (String name : selected) {
                        CollectionDefinition collection = catalog.requireForRead(sql, name);
                        targets.put(collection.getTableName(), collection);
                    }
                    for (CollectionDefinition collection : targets.values()) {
                        catalog.lockStorageForRead(sql, collection);
                    }
                    return null;
                });
    }

    /**
     * Refreshes planner statistics for one owned collection, including unloaded collections.
     *
     * @param name the collection or alias in the currently selected logical database
     * @param utility owns the already borrowed standalone utility session
     */
    public void analyze(String name, UtilityLease utility) {
        Checks.name(name);
        boolean[] executed = {false};
        OpenGaussMilvusException[] utilityFailure = {null};
        try {
            session.runBounded(sql -> {
                CollectionDefinition collection =
                        catalog.lockSharedAndRequireForWrite(sql, name);
                catalog.lockStorageForReadAndReadIdentity(sql, collection);
                String command = "ANALYZE " + catalog.table(collection);
                // Top-level ANALYZE runs separately while the primary transaction holds the
                // relation lock. The caller coordinates external namespace DDL with maintenance.
                try {
                    utility.execute(command, sql.remainingMillis());
                    executed[0] = true;
                } catch (OpenGaussMilvusException failure) {
                    utilityFailure[0] = failure;
                    throw failure;
                }
                return null;
            });
        } catch (OpenGaussMilvusException failure) {
            if (utilityFailure[0] != null) {
                if (failure != utilityFailure[0]) {
                    utilityFailure[0].addSuppressed(JdbcDiagnostics.failure(
                            "ANALYZE ownership guard cleanup failed", failure, "unknown",
                            OpenGaussMilvusException.STAGE_ANALYZE));
                }
                throw utilityFailure[0];
            }
            if (executed[0]) {
                throw JdbcDiagnostics.failure(
                        "ANALYZE completed but the JDBC ownership guard could not be released reliably",
                        failure, "committed", OpenGaussMilvusException.STAGE_ANALYZE);
            }
            throw failure;
        }
    }

    /**
     * Reports catalog membership without adopting an ordinary table.
     *
     * @param name the logical resource name or configuration key
     * @return catalog membership without adopting an ordinary table
     */
    public boolean has(String name) {
        Checks.name(name);
        return session.run(sql -> catalog.findForRead(sql, name).isPresent());
    }

    /**
     * Lists collections created by this Java adapter.
     *
     * @return managed collection names in the current namespace
     */
    public List<String> list() {
        return session.run(catalog::namesForRead);
    }

    /**
     * Describes persistent field identities across independent clients.
     *
     * @param name the logical resource name or configuration key
     * @param database the frozen effective logical database name
     * @return an independent official collection description
     */
    public DescribeCollectionResp describe(String name, String database) {
        Checks.name(name);
        return session.run(
                sql -> {
                    CollectionDefinition definition = catalog.requireForRead(sql, name);
                    List<String> fields = new ArrayList<>();
                    List<String> vectors = new ArrayList<>();
                    for (FieldDefinition field : definition.fields()) {
                        fields.add(field.getName());
                        if (field.isVector()) {
                            vectors.add(field.getName());
                        }
                    }
                    return DescribeCollectionResp.builder()
                            .collectionName(name)
                            .databaseName(database)
                            .aliases(catalog.aliases().names(sql, definition.getTableName()))
                            .description(definition.getDescription())
                            .collectionID(definition.getCollectionId())
                            .fieldNames(fields)
                            .vectorFieldNames(vectors)
                            .primaryFieldName(definition.primary().getName())
                            .enableDynamicField(definition.hasDynamic())
                            .autoID(definition.primary().isAutoId())
                            .collectionSchema(definition.toPublicSchema())
                            .consistencyLevel(definition.getConsistency())
                            .numOfPartitions(Long.valueOf(definition.partitionNames().size()))
                            .schemaVersion(definition.getSchemaRevision())
                            .build();
                });
    }

    /**
     * Drops only registered storage; external dependencies make the operation fail atomically.
     *
     * @param name the logical resource name or configuration key
     */
    public void drop(String name) {
        Checks.name(name);
        session.run(
                sql -> {
                    if (!catalog.lockStructureIfPresent(sql)) {
                        return null;
                    }
                    Optional<CollectionDefinition> found = catalog.findForUpdate(sql, name);
                    if (found.isPresent()) {
                        CollectionDefinition definition = found.get();
                        Checks.require(
                                name.equals(definition.getName()),
                                "Cannot drop collection through an alias");
                        Checks.require(
                                catalog.aliases().names(sql, definition.getTableName()).isEmpty(),
                                "Remove all aliases before dropping this collection");
                        if (catalog.hasRelation(sql, definition.getTableName())) {
                            catalog.lockStorageForDrop(sql, definition);
                            catalog.checkDrop(sql, catalog.table(definition));
                            new org.opengauss.milvus.function.Bm25Catalog(catalog)
                                    .dropRegistered(sql, definition);
                            sql.update("DROP TABLE " + catalog.table(definition) + " RESTRICT");
                        } else {
                            new org.opengauss.milvus.function.Bm25Catalog(catalog)
                                    .dropRegisteredIfPresent(sql, definition);
                        }
                        catalog.remove(sql, name);
                    }
                    return null;
                });
    }

    private void createStorage(
            org.opengauss.milvus.connection.SqlContext sql, CollectionDefinition definition)
            throws java.sql.SQLException {
        StringBuilder ddl =
                new StringBuilder("CREATE TABLE ")
                        .append(catalog.table(definition))
                        .append(" (\"_og_row_id\" BIGSERIAL PRIMARY KEY");
        ddl.append(", \"_og_deleted\" BOOLEAN NOT NULL DEFAULT FALSE");
        ddl.append(", \"_og_partition\" TEXT NOT NULL DEFAULT '_default'");
        ddl.append(", \"_og_dynamic\" JSONB NOT NULL DEFAULT '{}'::jsonb");
        for (FieldDefinition field : definition.storageFields()) {
            ddl.append(storageColumn(field));
        }
        sql.update(ddl.append(") WITH (fillfactor=").append(writeOptions.getFillfactor())
                .append(")").toString());
        FieldDefinition primary = definition.primary();
        String key = primary.getType() == DataType.VarChar
                ? "pg_catalog.md5(" + primary.column() + ")" : primary.column();
        sql.update("CREATE INDEX " + definition.getTableName() + "_pk_act ON "
                + catalog.table(definition) + " (" + key + ")");
        if (primary.isAutoId()) {
            sql.update("CREATE SEQUENCE "
                    + catalog.relation(autoIdSequenceName(definition))
                    + " START 1 OWNED BY "
                    + catalog.table(definition)
                    + "."
                    + PersistentCatalog.quote(definition.primary().column()));
            sql.update("COMMENT ON SEQUENCE " + catalog.relation(autoIdSequenceName(definition))
                    + " IS 'og_milvus:v1:auto_id:" + definition.getTableName().substring(9) + "'");
        }
    }

    private static String autoIdSequenceName(CollectionDefinition definition) {
        return definition.getTableName() + "_auto";
    }

    /**
     * Returns physical-version statistics independently of logical load state.
     *
     * @param name the logical resource name or configuration key
     * @return physical-version statistics independently of logical load state
     */
    public io.milvus.v2.service.collection.response.GetCollectionStatsResp stats(String name) {
        return session.run(
                sql -> {
                    CollectionDefinition collection = catalog.requireForRead(sql, name);
                    catalog.lockStorageForRead(sql, collection);
                    long count = sql.query(
                            "SELECT count(*) FROM " + catalog.table(collection) + " WHERE TRUE",
                            rows -> {
                                rows.next();
                                return rows.getLong(1);
                            },
                            java.util.Collections.emptyList());
                    return io.milvus.v2.service.collection.response.GetCollectionStatsResp.builder()
                            .numOfEntities(count)
                            .stats(java.util.Collections.singletonMap("row_count", String.valueOf(count)))
                            .build();
                });
    }
}
