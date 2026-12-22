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

import com.google.gson.Gson;

import io.milvus.v2.common.DataType;
import io.milvus.v2.exception.ErrorCode;

import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.index.IndexDefinition;
import org.opengauss.milvus.index.IndexFacts;
import org.opengauss.milvus.index.IndexSet;
import org.opengauss.milvus.index.PhysicalIndex;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.FieldDefinition;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.FileAttribute;
import java.nio.file.attribute.PosixFilePermission;
import java.nio.file.attribute.PosixFilePermissions;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Expands an owned ordinary sparse companion column and writes its migration manifest directly
 * with exclusive creation and fsync prior to transaction commit.
 *
 * @since 0.1.0
 */
public final class SparseFieldUpgrade {
    private static final Gson JSON = new Gson();
    private static final int VERSION = 1;
    private static final int MAX_BYTES = 4 * 1024 * 1024;
    private static final long TARGET_CAPACITY = 1000000000L;

    private final JdbcSession session;
    private final PersistentCatalog catalog;

    /**
     * Uses the JDBC session for namespace resolution and collection locking.
     *
     * @param session the client session
     */
    public SparseFieldUpgrade(JdbcSession session) {
        this.session = session;
        catalog = new PersistentCatalog(session);
    }

    /**
     * Checks or expands an owned ordinary sparse companion column and rebuilds its registered
     * physical index.
     *
     * @param name the collection name or alias
     * @param fieldName the stored sparse vector field
     * @param manifest the new migration manifest path when applying the upgrade
     * @param isDryRun whether to validate without altering storage
     * @return whether the sparse companion needs expansion or was expanded
     * @throws OpenGaussMilvusException if the column, manifest or attached objects fail validation
     */
    public boolean upgrade(String name, String fieldName, Path manifest, boolean isDryRun) {
        Checks.name(name);
        Checks.fieldReference(fieldName);
        Path target = isDryRun ? null : validateTarget(manifest);
        UpgradeState state = new UpgradeState(name, fieldName, target, isDryRun);
        boolean isSucceeded = false;
        boolean isFailureHandled = false;
        try {
            boolean isUpgraded = session.run(sql -> migrateSparseField(sql, state));
            isSucceeded = true;
            return isUpgraded;
        } catch (OpenGaussMilvusException | IllegalArgumentException | IllegalStateException
                | UnsupportedOperationException | NullPointerException | SecurityException failure) {
            isFailureHandled = true;
            handleFailure(failure, target, state.isManifestCreated);
            throw failure;
        } finally {
            if (!isSucceeded && !isFailureHandled && state.isManifestCreated && target != null
                    && !session.wasLastTransactionUnknown()) {
                try {
                    Files.deleteIfExists(target);
                } catch (IOException | SecurityException ignored) {
                    // Best-effort cleanup during abnormal termination.
                }
            }
        }
    }

    private boolean migrateSparseField(SqlContext sql, UpgradeState state) throws SQLException {
        CollectionDefinition collection = state.isDryRun
                ? catalog.requireForRead(sql, state.name)
                : catalog.lockSharedAndRequireForUpdate(sql, state.name);
        FieldDefinition field = collection.field(state.fieldName);
        Checks.require(field.getType() == DataType.SparseFloatVector && !field.isFunctionOutput(),
                "A stored ordinary sparse field is required");
        long identity = state.isDryRun ? catalog.lockStorageForReadAndReadIdentity(sql, collection)
                : catalog.lockStorageForDdlAndReadIdentity(sql, collection);
        RelationSnapshot before = relation(sql, catalog.table(collection), identity);
        long oldCapacity = sparseCapacity(before, field);
        Checks.require(oldCapacity == field.sparseCapacity(), "Sparse capacity differs from directory");
        if (oldCapacity == TARGET_CAPACITY) {
            return false;
        }
        IndexSet indexes = IndexSet.decode(catalog.indexes(sql, collection.getName()), collection);
        PhysicalIndex physicalIndex = new PhysicalIndex(catalog);
        List<IndexDefinition> toRebuild = new ArrayList<>();
        for (IndexDefinition index : indexes.all()) {
            physicalIndex.verify(sql, collection, index, before.facts);
            if (index.isPhysical() && state.fieldName.equals(index.getFieldName())) {
                toRebuild.add(index);
            }
        }
        if (state.target != null) {
            Map<String, Object> migration = new LinkedHashMap<>();
            migration.put("version", VERSION);
            migration.put("context", migrationContext(sql));
            migration.put("collection", collection.getName());
            migration.put("field", state.fieldName);
            migration.put("oldCapacity", oldCapacity);
            migration.put("newCapacity", TARGET_CAPACITY);
            migration.put("before", before);
            writeManifest(state, encodeManifest(migration));
            CollectionDefinition expanded = collection.expanded(field);
            rebuildSparseField(sql, expanded, expanded.field(state.fieldName), physicalIndex, toRebuild);
            catalog.replace(sql, expanded);
        }
        return true;
    }

    private void handleFailure(Throwable failure, Path target, boolean isCreated) {
        if (!isCreated || target == null) {
            return;
        }
        boolean isUnknown = session.wasLastTransactionUnknown()
                || (failure instanceof OpenGaussMilvusException
                        && "unknown".equals(((OpenGaussMilvusException) failure).getCommitOutcome()));
        boolean isRolledBack = !isUnknown;
        if (isRolledBack) {
            try {
                Files.deleteIfExists(target);
            } catch (IOException | SecurityException cleanup) {
                failure.addSuppressed(fileError("Cannot remove the rolled-back sparse migration manifest"));
            }
            return;
        }
        if (failure instanceof OpenGaussMilvusException) {
            OpenGaussMilvusException original = (OpenGaussMilvusException) failure;
            OpenGaussMilvusException retained = OpenGaussMilvusException.builder(
                            original.getErrorCode(),
                            original.getMessage() + "; sparse migration manifest retained at " + target)
                    .sqlState(original.getSqlState())
                    .commitOutcome(original.getCommitOutcome())
                    .stage(original.getStage())
                    .connectionLost(original.isConnectionLost())
                    .timedOut(original.isTimedOut())
                    .diagnostic(original.getDiagnostic())
                    .build();
            if (original.getCause() != null) {
                retained.initCause(original.getCause());
            }
            for (Throwable suppressed : original.getSuppressed()) {
                retained.addSuppressed(suppressed);
            }
            throw retained;
        }
    }

    private static Path validateTarget(Path manifest) {
        Checks.require(manifest != null, "A migration manifest path is required to apply changes");
        Path target = manifest.toAbsolutePath();
        Checks.require(target.getFileName() != null, "A manifest file name is required");
        Checks.require(!Files.exists(target, LinkOption.NOFOLLOW_LINKS),
                "The manifest target already exists");
        return target;
    }

    private static void writeManifest(UpgradeState state, byte[] contents) {
        try (FileChannel channel = openManifestChannel(state.target)) {
            state.isManifestCreated = true;
            ByteBuffer buffer = ByteBuffer.wrap(contents);
            while (buffer.hasRemaining()) {
                channel.write(buffer);
            }
            channel.force(true);
        } catch (IOException failure) {
            throw fileError("Cannot write a new sparse migration manifest");
        }
    }

    private static FileChannel openManifestChannel(Path target) throws IOException {
        EnumSet<StandardOpenOption> options =
                EnumSet.of(StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE);
        if (target.getFileSystem().supportedFileAttributeViews().contains("posix")) {
            FileAttribute<Set<PosixFilePermission>> mode =
                    PosixFilePermissions.asFileAttribute(PosixFilePermissions.fromString("rw-------"));
            return FileChannel.open(target, options, mode);
        }
        return FileChannel.open(target, options);
    }

    private static byte[] encodeManifest(Map<String, Object> manifest) {
        byte[] contents = JSON.toJson(manifest).getBytes(StandardCharsets.UTF_8);
        Checks.require(contents.length <= MAX_BYTES, "Migration manifest is too large");
        return contents;
    }

    private static long sparseCapacity(RelationSnapshot before, FieldDefinition field) {
        String actual = before.columns.stream()
                .filter(value -> field.searchColumn().equals(value.get(1)))
                .map(value -> normalizedType(value.get(2)))
                .findFirst().orElse("");
        Checks.require(actual.matches("sparsevec\\([1-9][0-9]{0,9}\\)"),
                "The sparse companion column has an unsupported physical type");
        long oldCapacity = Long.parseLong(actual.substring(10, actual.length() - 1));
        Checks.require(oldCapacity <= TARGET_CAPACITY, "The sparse companion exceeds supported capacity");
        return oldCapacity;
    }

    private static String normalizedType(String type) {
        return type.toLowerCase(Locale.ROOT).replace("pg_catalog.", "")
                .replace("character varying", "varchar");
    }

    private void rebuildSparseField(SqlContext sql, CollectionDefinition collection, FieldDefinition field,
            PhysicalIndex physicalIndex, List<IndexDefinition> toRebuild) throws SQLException {
        String table = catalog.table(collection);
        for (IndexDefinition index : toRebuild) {
            physicalIndex.drop(sql, collection, index);
        }
        String column = PersistentCatalog.quote(field.searchColumn());
        sql.update("ALTER TABLE " + table + " ALTER COLUMN " + column + " TYPE "
                + field.searchSqlType() + " USING (pg_catalog.regexp_replace("
                + column + "::text,'/[0-9]+$','/1000000000')::" + field.searchSqlType() + ")");
        for (IndexDefinition index : toRebuild) {
            physicalIndex.create(sql, collection, index);
        }
    }

    private String migrationContext(SqlContext sql) throws SQLException {
        return sql.query("SELECT d.oid::bigint,n.oid::bigint,n.nspname"
                        + " FROM pg_catalog.pg_database d CROSS JOIN pg_catalog.pg_namespace n"
                        + " WHERE d.datname=current_database() AND n.nspname=?",
                rows -> {
                    Checks.require(rows.next(), "Current SQL namespace is missing");
                    return rows.getLong(1) + ":" + rows.getLong(2) + ":" + rows.getString(3);
                }, Collections.singletonList(catalog.getNamespace()));
    }

    private static RelationSnapshot relation(SqlContext sql, String qualified, long identity)
            throws SQLException {
        RelationSnapshot result = new RelationSnapshot();
        result.identity = identity;
        result.rowCount = sql.query(
                "SELECT count(*) FROM " + qualified,
                rows -> {
                    rows.next();
                    return rows.getLong(1);
                });
        result.columns = columns(sql, identity);
        result.facts = IndexFacts.read(sql, identity);
        return result;
    }

    private static List<List<String>> columns(SqlContext sql, long identity) throws SQLException {
        return sql.query(
                "SELECT a.attnum::text, a.attname, pg_catalog.format_type(a.atttypid,a.atttypmod),"
                        + " a.attnotnull::text, pg_catalog.pg_get_expr(d.adbin,d.adrelid)"
                        + " FROM pg_catalog.pg_attribute a LEFT JOIN pg_catalog.pg_attrdef d"
                        + " ON d.adrelid=a.attrelid AND d.adnum=a.attnum"
                        + " WHERE a.attrelid=?::bigint::oid AND a.attnum>0 AND NOT a.attisdropped"
                        + " ORDER BY a.attnum",
                rows -> {
                    List<List<String>> resultRows = new ArrayList<>();
                    while (rows.next()) {
                        resultRows.add(Arrays.asList(
                                rows.getString(1), rows.getString(2), rows.getString(3),
                                rows.getString(4), rows.getString(5)));
                    }
                    return resultRows;
                },
                Collections.singletonList(identity));
    }

    private static OpenGaussMilvusException fileError(String message) {
        return new OpenGaussMilvusException(ErrorCode.CLIENT_ERROR, message, null, "not_started");
    }

    private static final class UpgradeState {
        private final String name;
        private final String fieldName;
        private final Path target;
        private final boolean isDryRun;
        private boolean isManifestCreated;

        private UpgradeState(String name, String fieldName, Path target, boolean isDryRun) {
            this.name = name;
            this.fieldName = fieldName;
            this.target = target;
            this.isDryRun = isDryRun;
        }
    }

    private static final class RelationSnapshot {
        private long identity;
        private long rowCount;
        private List<List<String>> columns;
        private transient IndexFacts facts;
    }
}
