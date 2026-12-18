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

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;

import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.FieldDefinition;

import java.sql.SQLException;

/**
 * Creates and verifies owned database ANN structures in the collection metadata transaction.
 *
 * @since 0.1.0
 */
public final class PhysicalIndex {
    private static final String MARKER = "opengauss-milvus-java-index:1:";

    private final PersistentCatalog catalog;

    /**
     * Shares the already locked namespace directory.
     *
     * @param catalog the current namespace directory
     */
    public PhysicalIndex(PersistentCatalog catalog) {
        this.catalog = catalog;
    }

    /**
     * Builds one owned physical index in the current transaction.
     *
     * @param sql the transaction executor
     * @param collection the locked definition
     * @param index the validated index contract
     * @return the unchanged collection definition
     * @throws SQLException if index creation fails
     */
    public CollectionDefinition create(
            SqlContext sql, CollectionDefinition collection, IndexDefinition index)
            throws SQLException {
        if (index.isBm25()) {
            new org.opengauss.milvus.function.Bm25Catalog(catalog).create(sql, collection, index);
            return collection;
        }
        if (!index.isPhysical()) {
            return collection;
        }
        FieldDefinition field = collection.field(index.getFieldName());
        validateDimension(field);
        catalog.lockStorageForDdl(sql, collection);
        sql.update(
                "CREATE INDEX "
                        + PersistentCatalog.quote(index.getPhysicalName())
                        + " ON "
                        + catalog.table(collection)
                        + " USING "
                        + method(index)
                        + " ("
                        + PersistentCatalog.quote(field.searchColumn())
                        + " "
                        + operatorClass(field, index)
                        + ") WITH ("
                        + options(index)
                        + ")");
        sql.update(
                "COMMENT ON INDEX "
                        + catalog.relation(index.getPhysicalName())
                        + " IS '"
                        + MARKER
                        + index.getPhysicalName()
                        + "'");
        verify(sql, collection, index);
        return collection;
    }

    static void validateDimension(FieldDefinition field) {
        if (field.getType() == DataType.BinaryVector) {
            Checks.require(
                    field.getDimension() <= 64000,
                    "Physical binary indexes require dimension <= 64000");
        } else if (field.getType() == DataType.Float16Vector) {
            Checks.require(
                    field.getDimension() <= 4000,
                    "Physical FP16 indexes require dimension <= 4000");
        } else {
            Checks.require(
                    field.getDimension() <= 2000,
                    "Physical dense indexes require dimension <= 2000");
        }
    }

    private static String method(IndexDefinition index) {
        return index.getResolvedIndexType() == IndexParam.IndexType.HNSW ? "hnsw" : "ivfflat";
    }

    private static String operatorClass(FieldDefinition field, IndexDefinition index) {
        String prefix =
                field.getType() == DataType.BinaryVector
                        ? "bit"
                        : field.getType() == DataType.Float16Vector
                                ? "halfvec"
                                : "vector";
        return prefix + "_" + index.getMetric().name().toLowerCase(java.util.Locale.ROOT) + "_ops";
    }

    private static int physicalConstruction(IndexDefinition index) {
        java.util.Map<String, Integer> parameters = index.getParameters();
        return Math.max(2 * parameters.get("M"), parameters.get("efConstruction"));
    }

    private static String options(IndexDefinition index) {
        java.util.Map<String, Integer> parameters = index.getParameters();
        if (index.getResolvedIndexType() == IndexParam.IndexType.HNSW) {
            return "m="
                    + parameters.get("M")
                    + ",ef_construction="
                    + physicalConstruction(index);
        }
        return "lists=" + parameters.get("nlist");
    }

    /**
     * Rejects missing, unmarked, invalid or differently attached SQL indexes before use or removal.
     *
     * @param sql the transaction executor
     * @param collection the locked definition
     * @param index the validated index contract
     * @return the database index OID, or zero for exact registrations
     * @throws SQLException if catalog inspection fails
     */
    public long verify(SqlContext sql, CollectionDefinition collection, IndexDefinition index)
            throws SQLException {
        if (index.isBm25()) {
            catalog.lockStorageForRead(sql, collection);
            return new org.opengauss.milvus.function.Bm25Catalog(catalog)
                    .verify(sql, collection, index);
        }
        catalog.lockStorageForRead(sql, collection);
        FieldDefinition field = collection.field(index.getFieldName());
        String opclass = operatorClass(field, index);
        IndexFacts facts = IndexFacts.forVerification(
                sql, catalog.table(collection), index.getPhysicalName(), field.searchColumn(), opclass);
        return verify(field, index, opclass, facts);
    }

    /**
     * Checks a contract against the locked main relation or its separate BM25 corpus.
     *
     * @param sql the transaction executor for corpus validation
     * @param collection the locked definition
     * @param index the registered index contract
     * @param facts the catalog facts for that relation
     * @return the owned ANN index identity, or zero for exact registrations
     * @throws SQLException if catalog inspection fails
     */
    public long verify(SqlContext sql, CollectionDefinition collection, IndexDefinition index, IndexFacts facts)
            throws SQLException {
        if (index.isBm25()) {
            return verify(sql, collection, index);
        }
        FieldDefinition field = collection.field(index.getFieldName());
        return verify(field, index, operatorClass(field, index), facts);
    }

    private static long verify(
            FieldDefinition field, IndexDefinition index, String opclass, IndexFacts facts) {
        long identity = 0L;
        if (index.isPhysical()) {
            java.util.Optional<IndexFacts.Entry> named = facts.named(index.getPhysicalName());
            Checks.require(named.isPresent(), "Owned physical index is missing");
            IndexFacts.Entry actual = named.get();
            Checks.require(
                    (MARKER + index.getPhysicalName()).equals(actual.marker)
                            && method(index).equals(actual.method)
                            && field.searchColumn().equals(actual.column)
                            && opclass.equals(actual.opclass),
                    "Physical index ownership or definition changed");
            Checks.require(actual.columns == 1 && actual.isValid && actual.isUnconditional,
                    "Physical index predicate or validity changed");
            verifyOptions(actual.options, index);
            identity = actual.oid;
        }
        Checks.require(!facts.hasCompetitor(field.searchColumn(), opclass, identity),
                "An external ANN index competes with the declared execution contract");
        return identity;
    }

    private static void verifyOptions(String stored, IndexDefinition index) {
        Checks.require(
                stored != null
                        && stored.startsWith("{")
                        && stored.endsWith("}")
                        && stored.length() <= 256,
                "Physical index options are invalid");
        java.util.Map<String, Integer> actual = new java.util.LinkedHashMap<>();
        try {
            for (String option : stored.substring(1, stored.length() - 1).split(",")) {
                int separator = option.indexOf('=');
                Checks.require(separator > 0, "Physical index options are invalid");
                String key = option.substring(0, separator).trim();
                Integer previous =
                        actual.put(key, Integer.valueOf(option.substring(separator + 1).trim()));
                Checks.require(previous == null, "Physical index options are duplicated");
            }
        } catch (NumberFormatException invalid) {
            Checks.require(false, "Physical index options are invalid");
        }
        java.util.Map<String, Integer> expected = new java.util.LinkedHashMap<>();
        if (index.getResolvedIndexType() == IndexParam.IndexType.HNSW) {
            expected.put("m", index.getParameters().get("M"));
            expected.put("ef_construction", physicalConstruction(index));
        } else {
            expected.put("lists", index.getParameters().get("nlist"));
        }
        Checks.require(expected.equals(actual), "Physical index parameters changed");
    }

    /**
     * Removes only the verified owned structure; SQL rollback restores it on later failure.
     *
     * @param sql the transaction executor
     * @param collection the locked definition
     * @param index the validated index contract
     * @throws SQLException if removal fails
     */
    public void drop(SqlContext sql, CollectionDefinition collection, IndexDefinition index)
            throws SQLException {
        if (index.isBm25()) {
            new org.opengauss.milvus.function.Bm25Catalog(catalog).drop(sql, collection, index);
            return;
        }

        verify(sql, collection, index);
        if (index.isPhysical()) {
            sql.update("DROP INDEX " + catalog.relation(index.getPhysicalName()));
        }
    }
}
