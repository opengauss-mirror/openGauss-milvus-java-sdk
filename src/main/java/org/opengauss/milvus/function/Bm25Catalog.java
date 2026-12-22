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

package org.opengauss.milvus.function;

import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.index.IndexDefinition;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;

import java.sql.ResultSet;
import java.sql.SQLException;
import java.util.Arrays;
import java.util.Collections;
import java.util.Map;
import java.util.Optional;

/**
 * Owns native BM25 indexes on transactionally rebuilt live corpora, never updated in place.
 *
 * @since 0.1.0
 */
public final class Bm25Catalog {
    private static String marker(CollectionDefinition collection, String kind) {
        Bm25Function function = collection.bm25().get();
        return "og_milvus:v1:bm25_" + kind + ":" + collection.getTableName().substring(9)
                + ":" + collection.field(function.getInputName()).getFieldId()
                + ":" + collection.field(function.getOutputName()).getFieldId();
    }

    private final PersistentCatalog catalog;

    /**
     * Uses the owning request's already locked namespace directory.
     *
     * @param catalog the managed collection directory
     */
    public Bm25Catalog(PersistentCatalog catalog) {
        this.catalog = catalog;
    }

    private static String name(CollectionDefinition collection) {
        return collection.getTableName() + "_bm25";
    }

    /**
     * Returns the generated, schema-qualified corpus identity.
     *
     * @param collection the managed source collection
     * @return its quoted corpus relation
     */
    public String table(CollectionDefinition collection) {
        return catalog.relation(name(collection));
    }

    /**
     * Applies supported coefficients and corpus-local scoring only within this SQL transaction.
     *
     * @param sql the current transaction executor
     * @param index the validated BM25 definition
     * @throws SQLException when the actual backend rejects a required setting
     */
    public void configure(SqlContext sql, IndexDefinition index) throws SQLException {
        for (Map.Entry<String, Double> entry : index.getBm25Parameters().entrySet()) {
            setting(sql, entry.getKey(), entry.getValue().toString());
        }
        setting(sql, "enable_bm25_taat", "on");
        setting(sql, "enable_bm25_global_idf", "off");
        setting(sql, "enable_seqscan", "off");
    }

    private static void setting(SqlContext sql, String name, String value) throws SQLException {
        sql.query(
                "SELECT pg_catalog.set_config(?,?,true)",
                rows -> Boolean.TRUE,
                Arrays.asList(name, value));
    }

    /**
     * Builds a native corpus and index with ownership markers in the source mutation transaction.
     *
     * @param sql the locked transaction
     * @param collection the managed collection
     * @param index the validated text index
     * @throws SQLException if any native DDL, copy or verification fails
     */
    public void create(SqlContext sql, CollectionDefinition collection, IndexDefinition index)
            throws SQLException {
        catalog.lockRows(sql, collection);
        boolean hasRelation =
                sql.query(
                        "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_class c JOIN"
                            + " pg_catalog.pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname=?"
                            + " AND c.relname=?)",
                        rows -> {
                            rows.next();
                            return rows.getBoolean(1);
                        },
                        Arrays.asList(catalog.getNamespace(), name(collection)));
        Checks.require(!hasRelation, "An unrelated relation occupies the BM25 corpus identity");
        configure(sql, index);
        sql.update(
                "CREATE TABLE "
                        + table(collection)
                        + " (\"_og_row_id\" BIGINT PRIMARY KEY,\"_og_text\" TEXT NOT NULL)");
        sql.update(
                "COMMENT ON TABLE "
                        + table(collection)
                        + " IS '"
                        + marker(collection, "corpus")
                        + "'");
        copyLiveRows(sql, collection);
        sql.update(
                "CREATE INDEX "
                        + PersistentCatalog.quote(index.getPhysicalName())
                        + " ON "
                        + table(collection)
                        + " USING bm25 (\"_og_text\") WITH (dict_path='DEFAULT')");
        sql.update(
                "COMMENT ON INDEX "
                        + catalog.relation(index.getPhysicalName())
                        + " IS '"
                        + marker(collection, "index")
                        + "'");
        verify(sql, collection, index);
    }

    /**
     * Rejects missing, unmarked or differently shaped corpus/index objects.
     *
     * @param sql the locked transaction
     * @param collection the managed source
     * @param index the registered index
     * @return the actual native BM25 index OID
     * @throws SQLException if inspection fails
     */
    public long verify(SqlContext sql, CollectionDefinition collection, IndexDefinition index)
            throws SQLException {
        sql.update("LOCK TABLE " + table(collection) + " IN ACCESS SHARE MODE");
        Checks.require(hasOwnedCorpus(sql, collection), "BM25 corpus ownership is invalid");
        verifyColumns(sql, collection);
        return sql.query(
                "SELECT c.oid::bigint,obj_description(c.oid,'pg_class'),a.amname,"
                    + " f.attname,i.indnatts,i.indisvalid FROM pg_catalog.pg_index i JOIN"
                    + " pg_catalog.pg_class c ON c.oid=i.indexrelid JOIN pg_catalog.pg_namespace n"
                    + " ON n.oid=c.relnamespace JOIN pg_catalog.pg_am a ON a.oid=c.relam JOIN"
                    + " pg_catalog.pg_attribute f ON f.attrelid=i.indrelid AND f.attnum=i.indkey[0]"
                    + " JOIN pg_catalog.pg_opclass o ON o.oid=i.indclass[0]"
                    + " WHERE n.nspname=? AND c.relname=? AND i.indrelid=?::regclass"
                    + " AND o.opcname='bm25_text_ops' AND c.reloptions::text='{dict_path=DEFAULT}'"
                    + " AND i.indpred IS NULL AND i.indexprs IS NULL AND i.indisready"
                    + " AND EXISTS (SELECT 1 FROM pg_catalog.pg_index p"
                    + " WHERE p.indrelid=i.indrelid AND p.indisprimary AND p.indisvalid"
                    + " AND p.indnatts=1 AND p.indkey[0]=1)",
                rows -> {
                    Checks.require(rows.next(), "Native BM25 index is missing");
                    long id = rows.getLong(1);
                    Checks.require(
                            marker(collection, "index").equals(rows.getString(2))
                                    && "bm25".equals(rows.getString(3))
                                    && "_og_text".equals(rows.getString(4))
                                    && rows.getInt(5) == 1
                                    && rows.getBoolean(6)
                                    && !rows.next(),
                            "Native BM25 index differs from its registration");
                    return id;
                },
                Arrays.asList(catalog.getNamespace(), index.getPhysicalName(), table(collection)));
    }

    private void verifyColumns(SqlContext sql, CollectionDefinition collection)
            throws SQLException {
        sql.query(
                "SELECT attname,atttypid::regtype::text,attnotnull FROM pg_catalog.pg_attribute"
                        + " WHERE attrelid=?::regclass AND attnum>0 AND NOT attisdropped ORDER BY"
                        + " attnum",
                rows -> {
                    Checks.require(
                            column(rows, "_og_row_id", "bigint")
                                    && column(rows, "_og_text", "text")
                                    && !rows.next(),
                            "BM25 corpus columns are invalid");
                    return Boolean.TRUE;
                },
                Collections.singletonList(table(collection)));
    }

    private static boolean column(ResultSet rows, String name, String type) throws SQLException {
        return rows.next()
                && name.equals(rows.getString(1))
                && type.equals(rows.getString(2))
                && rows.getBoolean(3);
    }

    /**
     * Drops only the verified corpus and its native index, protecting external dependencies.
     *
     * @param sql the current transaction
     * @param collection the managed source collection
     * @param index the registered native text index
     * @throws SQLException when validation or RESTRICT removal fails
     */
    public void drop(SqlContext sql, CollectionDefinition collection, IndexDefinition index)
            throws SQLException {
        catalog.lockRows(sql, collection);
        sql.update("LOCK TABLE " + table(collection) + " IN ACCESS EXCLUSIVE MODE");
        verify(sql, collection, index);
        catalog.checkDrop(sql, table(collection));
        sql.update("DROP TABLE " + table(collection) + " RESTRICT");
    }

    /**
     * Replaces the live corpus only after a complete source mutation, preserving rollback.
     *
     * @param sql the mutation transaction
     * @param collection the updated source definition
     * @throws SQLException if drop, copy or native build fails
     */
    public void synchronize(SqlContext sql, CollectionDefinition collection) throws SQLException {
        Optional<IndexDefinition> registered = registered(sql, collection);
        if (registered.isPresent()) {
            drop(sql, collection, registered.get());
            create(sql, collection, registered.get());
        }
    }

    /**
     * Removes a registered corpus before collection storage is dropped in the same transaction.
     *
     * @param sql the collection transaction
     * @param collection the managed collection
     * @throws SQLException when verified corpus removal fails
     */
    public void dropRegistered(SqlContext sql, CollectionDefinition collection)
            throws SQLException {
        Optional<IndexDefinition> registered = registered(sql, collection);
        if (registered.isPresent() && catalog.hasRelation(sql, name(collection))) {
            drop(sql, collection, registered.get());
        }
    }

    /**
     * Removes a registered corpus when the main collection table is already missing.
     *
     * @param sql the collection transaction
     * @param collection the managed collection
     * @throws SQLException when dependency protection prevents corpus removal
     */
    public void dropRegisteredIfPresent(SqlContext sql, CollectionDefinition collection)
            throws SQLException {
        Optional<IndexDefinition> registered = registered(sql, collection);
        if (registered.isPresent() && hasOwnedCorpus(sql, collection)) {
            sql.update("LOCK TABLE " + table(collection) + " IN ACCESS EXCLUSIVE MODE");
            if (hasOwnedCorpus(sql, collection)) {
                verify(sql, collection, registered.get());
                catalog.checkDrop(sql, table(collection));
                sql.update("DROP TABLE IF EXISTS " + table(collection) + " RESTRICT");
            }
        }
    }

    private boolean hasOwnedCorpus(SqlContext sql, CollectionDefinition collection)
            throws SQLException {
        return sql.query(
                "SELECT c.relkind,obj_description(c.oid,'pg_class') FROM"
                        + " pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON"
                        + " n.oid=c.relnamespace WHERE n.nspname=? AND c.relname=?",
                rows -> {
                    if (!rows.next()) {
                        return Boolean.FALSE;
                    }
                    boolean isOwned =
                            "r".equals(rows.getString(1))
                                    && marker(collection, "corpus").equals(rows.getString(2))
                                    && !rows.next();
                    Checks.require(isOwned, "BM25 corpus ownership is invalid");
                    return Boolean.TRUE;
                },
                Arrays.asList(catalog.getNamespace(), name(collection)));
    }

    private Optional<IndexDefinition> registered(SqlContext sql, CollectionDefinition collection)
            throws SQLException {
        if (!collection.bm25().isPresent()) {
            return Optional.empty();
        }
        return org.opengauss.milvus.index.IndexSet.decode(
                        catalog.indexes(sql, collection.getName()), collection)
                .select(collection.bm25().get().getOutputName(), null)
                .filter(IndexDefinition::isBm25);
    }

    private void copyLiveRows(SqlContext sql, CollectionDefinition collection) throws SQLException {
        String source =
                PersistentCatalog.quote(
                        collection.field(collection.bm25().get().getInputName()).column());
        sql.update(
                "INSERT INTO "
                        + table(collection)
                        + " SELECT \"_og_row_id\","
                        + source
                        + "::text FROM "
                        + catalog.table(collection)
                        + " WHERE NOT \"_og_deleted\" AND "
                        + source
                        + " IS NOT NULL");
    }
}
