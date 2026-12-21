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

package org.opengauss.milvus.integration;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import io.milvus.grpc.LoadState;
import io.milvus.response.QueryResultsWrapper;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.exception.ErrorCode;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.DescribeCollectionReq;
import io.milvus.v2.service.collection.request.GetCollectionStatsReq;
import io.milvus.v2.service.collection.request.GetLoadStateReq;
import io.milvus.v2.service.collection.request.HasCollectionReq;
import io.milvus.v2.service.collection.request.RefreshLoadReq;
import io.milvus.v2.service.database.request.CreateDatabaseReq;
import io.milvus.v2.service.database.request.DescribeDatabaseReq;
import io.milvus.v2.service.index.request.DescribeIndexReq;
import io.milvus.v2.service.index.request.ListIndexesReq;
import io.milvus.v2.service.partition.request.CreatePartitionReq;
import io.milvus.v2.service.partition.request.GetPartitionStatsReq;
import io.milvus.v2.service.partition.request.HasPartitionReq;
import io.milvus.v2.service.partition.request.ListPartitionsReq;
import io.milvus.v2.service.utility.request.CreateAliasReq;
import io.milvus.v2.service.utility.request.DescribeAliasReq;
import io.milvus.v2.service.utility.request.ListAliasesReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.HybridSearchReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryIteratorReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.SearchIteratorReqV2;
import io.milvus.v2.service.vector.request.UpsertReq;
import io.milvus.v2.service.vector.request.data.EmbeddedText;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.SearchResp;

import org.opengauss.milvus.JdbcConnectionConfig;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.iterator.OpenGaussQueryIterator;
import org.opengauss.milvus.iterator.OpenGaussSearchIterator;

import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Properties;
import java.util.UUID;
import java.util.concurrent.TimeUnit;

/**
 * End-to-end real openGauss runner validating the read-only minimal-privilege matrix (C08/SP06)
 * using default_transaction_read_only = on and explicit rootSchema configuration.
 *
 * @since 0.1.0
 */
public final class ReadOnlyMatrixRunner {
    private final Properties settings;
    private int checks;

    private ReadOnlyMatrixRunner(Properties settings) {
        this.settings = settings;
    }

    /**
     * Runs the full read-only minimal privilege matrix using credentials read from stdin.
     *
     * @param arguments unused
     * @throws Exception if any check fails
     */
    public static void main(String[] arguments) throws Exception {
        Properties props = new Properties();
        props.load(System.in);
        Class.forName("org.opengauss.Driver");
        ReadOnlyMatrixRunner runner = new ReadOnlyMatrixRunner(props);
        try {
            runner.execute();
        } finally {
            props.clear();
        }
    }

    private void execute() throws Exception {
        String suffix = UUID.randomUUID().toString().replace("-", "").substring(0, 12);
        String emptyRoot = "ro_empty_" + suffix;
        String initRoot = "ro_init_" + suffix;
        List<String> schemasToDrop = new ArrayList<>();
        verifyReaderSessionReadOnly();
        try (Connection admin = connect(settings.getProperty("adminUser"), settings.getProperty("adminPassword"))) {
            createMinimalPrivilegeSchema(admin, emptyRoot);
            schemasToDrop.add(emptyRoot);
            createMinimalPrivilegeSchema(admin, initRoot);
            schemasToDrop.add(initRoot);
            try (OpenGaussMilvusClient reader = readerClient(emptyRoot)) {
                verifyEmptyRootSchema(reader);
            }
            String emptyDb = "ro_db_empty_" + suffix;
            String initDb = "ro_db_init_" + suffix;
            runInitializedMatrix(admin, initRoot, emptyDb, initDb, schemasToDrop);
        } finally {
            dropTemporarySchemas(schemasToDrop);
        }
        ReportOutput.line("ReadOnlyMatrixRunner PASS: checks=" + checks);
    }

    private void runInitializedMatrix(
            Connection admin, String initRoot, String emptyDb, String initDb, List<String> schemasToDrop)
            throws Exception {
        try (OpenGaussMilvusClient writer = writerClient(initRoot)) {
            createGrantedDatabase(writer, admin, initRoot, emptyDb, schemasToDrop);
            createGrantedDatabase(writer, admin, initRoot, initDb, schemasToDrop);
            writer.useDatabase("default");
            prepareHybridCollection(writer, "ro_col_default");
            writer.useDatabase(initDb);
            prepareHybridCollection(writer, "ro_col_nondefault");
            verifyReaderWithoutAliases(initRoot, emptyDb, initDb);
            writer.useDatabase("default");
            writer.createAlias(CreateAliasReq.builder()
                    .collectionName("ro_col_default").alias("ro_alias_default").build());
            writer.useDatabase(initDb);
            writer.createAlias(CreateAliasReq.builder()
                    .collectionName("ro_col_nondefault").alias("ro_alias_nondefault").build());
            verifyReaderWithAliases(initRoot, initDb);
            verifyBm25RebuildReadability(writer, initRoot, "default", "ro_col_default");
            verifyBm25RebuildReadability(writer, initRoot, initDb, "ro_col_nondefault");
        }
    }

    private void createGrantedDatabase(
            OpenGaussMilvusClient writer, Connection admin, String initRoot,
            String dbName, List<String> schemasToDrop) throws Exception {
        writer.createDatabase(CreateDatabaseReq.builder().databaseName(dbName).build());
        String schema = physicalSchema(admin, initRoot, dbName);
        schemasToDrop.add(schema);
        grantMinimalPrivileges(admin, schema);
    }

    private void verifyReaderWithoutAliases(String initRoot, String emptyDb, String initDb) throws Exception {
        try (OpenGaussMilvusClient reader = readerClient(initRoot)) {
            verifyDatabaseListAndDescribe(reader, emptyDb, initDb);
            reader.useDatabase(emptyDb);
            verifyEmptyNamespaceReads(reader, "ro_missing");
            reader.useDatabase("default");
            verifyInitializedNamespaceReads(reader, "ro_col_default", "default", false, null);
            reader.useDatabase(initDb);
            verifyInitializedNamespaceReads(reader, "ro_col_nondefault", initDb, false, null);
        }
    }

    private void verifyReaderWithAliases(String initRoot, String initDb) throws Exception {
        try (OpenGaussMilvusClient reader = readerClient(initRoot)) {
            reader.useDatabase("default");
            verifyInitializedNamespaceReads(
                    reader, "ro_col_default", "default", true, "ro_alias_default");
            reader.useDatabase(initDb);
            verifyInitializedNamespaceReads(
                    reader, "ro_col_nondefault", initDb, true, "ro_alias_nondefault");
        }
    }

    private void dropTemporarySchemas(List<String> schemasToDrop) throws Exception {
        try (Connection admin = connect(
                settings.getProperty("adminUser"), settings.getProperty("adminPassword"))) {
            for (int i = schemasToDrop.size() - 1; i >= 0; i--) {
                try (Statement sql = admin.createStatement()) {
                    sql.execute("DROP SCHEMA IF EXISTS \"" + schemasToDrop.get(i) + "\" CASCADE");
                }
            }
        }
    }

    private void verifyReaderSessionReadOnly() throws Exception {
        try (Connection readerConn = connect(
                settings.getProperty("readerUser"), settings.getProperty("readerPassword"));
                Statement sql = readerConn.createStatement()) {
            try (ResultSet rs = sql.executeQuery("SHOW default_transaction_read_only")) {
                require(rs.next() && "on".equalsIgnoreCase(rs.getString(1)),
                        "milvus_reader must have default_transaction_read_only = on");
            }
            try (ResultSet rs = sql.executeQuery("SHOW transaction_read_only")) {
                require(rs.next() && "on".equalsIgnoreCase(rs.getString(1)),
                        "milvus_reader session must have transaction_read_only = on");
            }
        }
    }

    private void verifyEmptyRootSchema(OpenGaussMilvusClient reader) throws Exception {
        List<String> dbs = reader.listDatabases().getDatabaseNames();
        require(Collections.singletonList("default").equals(dbs),
                "Empty root schema listDatabases must return [default], got " + dbs);
        require("default".equals(reader.describeDatabase(
                DescribeDatabaseReq.builder().databaseName("default").build()).getDatabaseName()),
                "describeDatabase(default) must succeed on empty root schema");
        expectInvalidParams("Logical database does not exist", () -> reader.describeDatabase(
                DescribeDatabaseReq.builder().databaseName("nonexistent_db").build()));
        reader.useDatabase("default");
        expectInvalidParams("Logical database does not exist", () -> reader.useDatabase("nonexistent_db"));
        verifyEmptyNamespaceReads(reader, "missing_col");
    }

    private void verifyEmptyNamespaceReads(OpenGaussMilvusClient reader, String missing) {
        require(reader.listCollections().getCollectionNames().isEmpty(),
                "Empty namespace listCollections must return empty list");
        require(!reader.hasCollection(HasCollectionReq.builder().collectionName(missing).build()),
                "Empty namespace hasCollection must return false");

        FloatVec probeVec = new FloatVec(Arrays.asList(1F, 0F));
        List<ThrowingRunnable> coldReads = Arrays.asList(
                () -> reader.describeCollection(DescribeCollectionReq.builder().collectionName(missing).build()),
                () -> reader.getCollectionStats(GetCollectionStatsReq.builder().collectionName(missing).build()),
                () -> reader.getLoadState(GetLoadStateReq.builder().collectionName(missing).build()),
                () -> reader.getLoadStateV2(GetLoadStateReq.builder().collectionName(missing).build()),
                () -> reader.refreshLoad(RefreshLoadReq.builder().collectionName(missing).build()),
                () -> reader.listPartitions(ListPartitionsReq.builder().collectionName(missing).build()),
                () -> reader.hasPartition(
                        HasPartitionReq.builder().collectionName(missing).partitionName("_default").build()),
                () -> reader.getPartitionStats(
                        GetPartitionStatsReq.builder().collectionName(missing).partitionName("_default").build()),
                () -> reader.listAliases(ListAliasesReq.builder().collectionName(missing).build()),
                () -> reader.describeAlias(DescribeAliasReq.builder().alias("missing_alias").build()),
                () -> reader.listIndexes(ListIndexesReq.builder().collectionName(missing).build()),
                () -> reader.describeIndex(
                        DescribeIndexReq.builder().collectionName(missing).fieldName("dense_a").build()),
                () -> reader.get(GetReq.builder().collectionName(missing).ids(Collections.singletonList(1L)).build()),
                () -> reader.query(QueryReq.builder().collectionName(missing).limit(1).build()),
                () -> reader.search(SchemaDsl.singleVectorSearch(missing, "dense_a", probeVec, 1)),
                () -> reader.hybridSearch(hybridReq(missing, "database")),
                () -> reader.queryIterator(
                        QueryIteratorReq.builder().collectionName(missing).batchSize(2).limit(2).build()),
                () -> reader.queryIterator(
                        QueryIteratorReq.builder().collectionName(missing).batchSize(2).limit(-1).build()),
                () -> reader.searchIteratorV2(SearchIteratorReqV2.builder()
                        .collectionName(missing).vectorFieldName("dense_a")
                        .vectors(Collections.singletonList(probeVec)).batchSize(2).limit(2).topK(2).build()));
        for (ThrowingRunnable call : coldReads) {
            expectUninitializedCatalog(call);
        }
    }

    private void verifyDatabaseListAndDescribe(
            OpenGaussMilvusClient reader, String emptyDb, String initDb) {
        List<String> names = reader.listDatabases().getDatabaseNames();
        require(names.contains("default") && names.contains(emptyDb) && names.contains(initDb),
                "listDatabases missing expected databases: " + names);
        require(emptyDb.equals(reader.describeDatabase(
                DescribeDatabaseReq.builder().databaseName(emptyDb).build()).getDatabaseName()),
                "describeDatabase failed for emptyDb");
        require(initDb.equals(reader.describeDatabase(
                DescribeDatabaseReq.builder().databaseName(initDb).build()).getDatabaseName()),
                "describeDatabase failed for initDb");
    }

    private void verifyInitializedNamespaceReads(
            OpenGaussMilvusClient reader, String col, String dbName, boolean hasAlias, String alias)
            throws Exception {
        verifyMetadataReads(reader, col, dbName);
        verifyAliasAndIndexReads(reader, col, hasAlias, alias);
        String target = hasAlias ? alias : col;
        verifyVectorAndQueryReads(reader, target);
        verifyIteratorReads(reader, target);
        verifyAsyncReads(reader, target);
    }

    private void verifyMetadataReads(OpenGaussMilvusClient reader, String col, String dbName) {
        require(reader.listCollections().getCollectionNames().contains(col),
                "listCollections missing " + col);
        require(reader.hasCollection(HasCollectionReq.builder().collectionName(col).build()),
                "hasCollection false for " + col);
        require(dbName.equals(reader.describeCollection(
                DescribeCollectionReq.builder().collectionName(col).build()).getDatabaseName()),
                "describeCollection wrong dbName");
        require(reader.getCollectionStats(
                GetCollectionStatsReq.builder().collectionName(col).build()).getNumOfEntities() == 3L,
                "getCollectionStats expected 3");
        require(Boolean.TRUE.equals(reader.getLoadState(
                GetLoadStateReq.builder().collectionName(col).build())),
                "getLoadState expected true");
        require(reader.getLoadStateV2(
                GetLoadStateReq.builder().collectionName(col).build()).getState() == LoadState.LoadStateLoaded,
                "getLoadStateV2 expected LoadStateLoaded");
        reader.refreshLoad(RefreshLoadReq.builder().collectionName(col).build());
        List<String> parts = reader.listPartitions(ListPartitionsReq.builder().collectionName(col).build());
        require(parts.contains("_default") && parts.contains("p1"), "listPartitions missing expected: " + parts);
        require(Boolean.TRUE.equals(reader.hasPartition(
                HasPartitionReq.builder().collectionName(col).partitionName("p1").build())),
                "hasPartition(p1) expected true");
        require(reader.getPartitionStats(
                GetPartitionStatsReq.builder().collectionName(col).partitionName("p1").build())
                .getNumOfEntities() == 1L, "getPartitionStats(p1) expected 1");
    }

    private void verifyAliasAndIndexReads(
            OpenGaussMilvusClient reader, String col, boolean hasAlias, String alias) {
        List<String> aliases = reader.listAliases(ListAliasesReq.builder().collectionName(col).build()).getAlias();
        if (!hasAlias) {
            require(aliases.isEmpty(), "Expected empty aliases before alias table init");
            expectInvalidParams("Alias does not exist", () -> reader.describeAlias(
                    DescribeAliasReq.builder().alias("absent_alias").build()));
        } else {
            require(aliases.contains(alias), "listAliases missing " + alias);
            require(col.equals(reader.describeAlias(
                    DescribeAliasReq.builder().alias(alias).build()).getCollectionName()),
                    "describeAlias mismatch");
            require(reader.hasCollection(HasCollectionReq.builder().collectionName(alias).build()),
                    "hasCollection via alias failed");
            String described = reader.describeCollection(
                    DescribeCollectionReq.builder().collectionName(alias).build()).getCollectionName();
            require(col.equals(described) || alias.equals(described),
                    "describeCollection via alias failed");
        }
        List<String> indexes = reader.listIndexes(ListIndexesReq.builder().collectionName(col).build());
        require(indexes.size() == 2, "listIndexes expected 2, got " + indexes);
        for (String field : Arrays.asList("dense_a", "sparse_text")) {
            int descCount = reader.describeIndex(DescribeIndexReq.builder()
                    .collectionName(col).fieldName(field).build()).getIndexDescriptions().size();
            require(descCount == 1, "describeIndex(" + field + ") failed");
        }
    }

    private void verifyVectorAndQueryReads(OpenGaussMilvusClient reader, String target) {
        require(reader.get(GetReq.builder().collectionName(target)
                .ids(Arrays.asList(1L, 3L)).build()).getQueryResults().size() == 2, "get failed");
        require(reader.query(QueryReq.builder().collectionName(target)
                .filter("custom_key >= 1").limit(10).build()).getQueryResults().size() == 3, "query failed");
        require(Long.valueOf(3L).equals(reader.query(QueryReq.builder().collectionName(target)
                .outputFields(Collections.singletonList("count(*)")).build())
                .getQueryResults().get(0).getEntity().get("count(*)")), "query count(*) failed");
        SearchResp denseResp = reader.search(SchemaDsl.singleVectorSearch(
                target, "dense_a", new FloatVec(Arrays.asList(1F, 0F)), 2));
        require(denseResp.getSearchResults().get(0).size() == 2, "dense search failed");
        SearchResp bm25Resp = reader.search(SchemaDsl.singleVectorSearch(
                target, "sparse_text", new EmbeddedText("database"), 3));
        require(!bm25Resp.getSearchResults().get(0).isEmpty(), "BM25 search failed");
        SearchResp hybridResp = reader.hybridSearch(hybridReq(target, "database"));
        require(!hybridResp.getSearchResults().get(0).isEmpty(), "hybridSearch failed");
    }

    private void verifyIteratorReads(OpenGaussMilvusClient reader, String target) {
        int boundedCount = drainQueryIterator(reader, target, 2);
        require(boundedCount == 2, "queryIterator(limit=2) expected 2, got " + boundedCount);
        int streamCount = drainQueryIterator(reader, target, -1);
        require(streamCount == 3, "queryIterator(limit=-1) expected 3, got " + streamCount);
        int searchIterCount = 0;
        try (OpenGaussSearchIterator it = reader.searchIteratorV2(SearchIteratorReqV2.builder()
                .collectionName(target).vectorFieldName("dense_a")
                .vectors(Collections.singletonList(new FloatVec(Arrays.asList(1F, 0F))))
                .batchSize(1).limit(2).topK(2).build())) {
            while (true) {
                List<SearchResp.SearchResult> page = it.next();
                if (page.isEmpty()) {
                    break;
                }
                searchIterCount += page.size();
            }
        }
        require(searchIterCount == 2, "searchIteratorV2 expected 2, got " + searchIterCount);
    }

    private static int drainQueryIterator(OpenGaussMilvusClient reader, String target, long limit) {
        int count = 0;
        try (OpenGaussQueryIterator it = reader.queryIterator(QueryIteratorReq.builder()
                .collectionName(target).batchSize(2).limit(limit).build())) {
            while (true) {
                List<QueryResultsWrapper.RowRecord> page = it.next();
                if (page.isEmpty()) {
                    break;
                }
                count += page.size();
            }
        }
        return count;
    }

    private void verifyAsyncReads(OpenGaussMilvusClient reader, String target) throws Exception {
        require(reader.getAsync(GetReq.builder().collectionName(target)
                .ids(Collections.singletonList(1L)).build()).get(10, TimeUnit.SECONDS)
                .getQueryResults().size() == 1, "getAsync failed");
        require(reader.queryAsync(QueryReq.builder().collectionName(target)
                .filter("custom_key == 1").limit(1).build()).get(10, TimeUnit.SECONDS)
                .getQueryResults().size() == 1, "queryAsync failed");
        require(!reader.searchAsync(SchemaDsl.singleVectorSearch(
                target, "sparse_text", new EmbeddedText("database"), 2))
                .get(10, TimeUnit.SECONDS).getSearchResults().get(0).isEmpty(), "searchAsync BM25 failed");
        require(!reader.hybridSearchAsync(hybridReq(target, "database"))
                .get(10, TimeUnit.SECONDS).getSearchResults().get(0).isEmpty(), "hybridSearchAsync failed");
    }

    private void verifyBm25RebuildReadability(
            OpenGaussMilvusClient writer, String rootSchema, String dbName, String col) throws Exception {
        writer.useDatabase(dbName);
        // Insert & upsert force BM25 corpus DROP TABLE + CREATE TABLE + CREATE INDEX.
        writer.insert(InsertReq.builder().collectionName(col)
                .data(Collections.singletonList(hybridRow(4L, "quantum telemetry engine", "[0.5, 0.5]"))).build());
        writer.upsert(UpsertReq.builder().collectionName(col)
                .data(Collections.singletonList(hybridRow(1L, "quantum vector storage", "[1.0, 0.0]"))).build());

        try (OpenGaussMilvusClient reader = readerClient(rootSchema)) {
            reader.useDatabase(dbName);
            SearchResp bm25AfterRebuild = reader.search(SchemaDsl.singleVectorSearch(
                    col, "sparse_text", new EmbeddedText("quantum"), 5));
            require(bm25AfterRebuild.getSearchResults().get(0).size() == 2,
                    "BM25 search after corpus rebuild expected 2 hits, got "
                            + bm25AfterRebuild.getSearchResults().get(0).size());
            SearchResp hybridAfterRebuild = reader.hybridSearch(hybridReq(col, "quantum"));
            require(!hybridAfterRebuild.getSearchResults().get(0).isEmpty(),
                    "hybridSearch after BM25 corpus rebuild failed");
        }
    }

    private void prepareHybridCollection(OpenGaussMilvusClient writer, String name) {
        CreateCollectionReq.CollectionSchema schema = CreateCollectionReq.CollectionSchema.builder().build();
        schema.addField(SchemaDsl.int64Pk("custom_key"));
        schema.addField(SchemaDsl.varcharField("text", 256, true));
        schema.addField(SchemaDsl.floatVecField("dense_a", 2));
        schema.addField(SchemaDsl.sparseVecField("sparse_text"));
        schema.addFunction(SchemaDsl.bm25Function("bm25_fn", "text", "sparse_text"));
        writer.createCollection(CreateCollectionReq.builder()
                .collectionName(name).collectionSchema(schema).build());
        writer.createPartition(CreatePartitionReq.builder().collectionName(name).partitionName("p1").build());
        writer.insert(InsertReq.builder().collectionName(name).data(Arrays.asList(
                hybridRow(1L, "database vector transaction", "[1.0, 0.0]"),
                hybridRow(2L, "database engine index", "[0.8, 0.2]"))).build());
        writer.insert(InsertReq.builder().collectionName(name).partitionName("p1")
                .data(Collections.singletonList(hybridRow(3L, "graph search database", "[0.0, 1.0]"))).build());
        writer.createIndex(SchemaDsl.createIndexReq(
                name,
                SchemaDsl.hnswIndex("dense_a", "idx_dense", IndexParam.MetricType.L2,
                        Collections.singletonMap("M", 8)),
                SchemaDsl.bm25Index("sparse_text", "idx_bm25", null)));
        SchemaDsl.load(writer, name);
    }

    private static JsonObject hybridRow(long id, String text, String vecJson) {
        JsonObject row = new JsonObject();
        row.addProperty("custom_key", id);
        row.addProperty("text", text);
        row.add("dense_a", JsonParser.parseString(vecJson));
        return row;
    }

    private static HybridSearchReq hybridReq(String collection, String queryText) {
        return SchemaDsl.denseTextRrfHybrid(collection, "dense_a", "sparse_text", queryText, 3);
    }

    private OpenGaussMilvusClient writerClient(String rootSchema) {
        return clientFor("writerUser", "writerPassword", rootSchema);
    }

    private OpenGaussMilvusClient readerClient(String rootSchema) {
        // Deliberately do NOT set currentSchema driverProperty — validate explicit rootSchema directly!
        return clientFor("readerUser", "readerPassword", rootSchema);
    }

    private OpenGaussMilvusClient clientFor(String userKey, String passwordKey, String rootSchema) {
        return new OpenGaussMilvusClient(JdbcConnectionConfig.builder()
                .url(settings.getProperty("url"))
                .user(settings.getProperty(userKey))
                .password(settings.getProperty(passwordKey).toCharArray())
                .rootSchema(rootSchema)
                .build());
    }

    private Connection connect(String user, String password) throws Exception {
        Properties props = new Properties();
        props.setProperty("user", user);
        props.setProperty("password", password);
        props.setProperty("loggerLevel", "OFF");
        return DriverManager.getConnection(settings.getProperty("url"), props);
    }

    private void createMinimalPrivilegeSchema(Connection admin, String schema) throws Exception {
        String writer = settings.getProperty("writerUser");
        try (Statement sql = admin.createStatement()) {
            sql.execute("CREATE SCHEMA \"" + schema + "\" AUTHORIZATION \"" + writer + "\"");
        }
        grantMinimalPrivileges(admin, schema);
    }

    private void grantMinimalPrivileges(Connection admin, String schema) throws Exception {
        String writer = settings.getProperty("writerUser");
        String reader = settings.getProperty("readerUser");
        try (Statement sql = admin.createStatement()) {
            sql.execute("GRANT USAGE ON SCHEMA \"" + schema + "\" TO \"" + reader + "\"");
            sql.execute("GRANT SELECT ON ALL TABLES IN SCHEMA \"" + schema + "\" TO \"" + reader + "\"");
            sql.execute("ALTER DEFAULT PRIVILEGES FOR ROLE \"" + writer + "\" IN SCHEMA \"" + schema
                    + "\" GRANT SELECT ON TABLES TO \"" + reader + "\"");
        }
    }

    private static String physicalSchema(Connection admin, String rootSchema, String dbName) throws Exception {
        try (PreparedStatement sql = admin.prepareStatement(
                "SELECT schema_name FROM \"" + rootSchema + "\".\"_og_milvus_java_databases\""
                        + " WHERE database_name=?")) {
            sql.setString(1, dbName);
            try (ResultSet rs = sql.executeQuery()) {
                if (!rs.next()) {
                    throw new AssertionError("Missing physical schema for logical db " + dbName);
                }
                return rs.getString(1);
            }
        }
    }

    private void expectUninitializedCatalog(ThrowingRunnable action) {
        expectInvalidParams("Collection catalog is not initialized", action);
    }

    private void expectInvalidParams(String expectedMessage, ThrowingRunnable action) {
        try {
            action.run();
        } catch (OpenGaussMilvusException failure) {
            require(failure.getErrorCode() == ErrorCode.INVALID_PARAMS,
                    "Expected INVALID_PARAMS, got " + failure.getErrorCode()
                            + " sqlState=" + failure.getSqlState() + " msg=" + failure.getMessage());
            require(failure.getSqlState() == null,
                    "Expected clean validation failure without SQL error, got SQLSTATE=" + failure.getSqlState());
            require(expectedMessage.equals(failure.getMessage()),
                    "Expected message '" + expectedMessage + "', got '" + failure.getMessage() + "'");
            return;
        } catch (InterruptedException other) {
            Thread.currentThread().interrupt();
            throw new AssertionError("Unexpected interruption", other);
        }
        throw new AssertionError("Expected OpenGaussMilvusException: " + expectedMessage);
    }

    private void require(boolean isSatisfied, String message) {
        if (!isSatisfied) {
            throw new AssertionError(message);
        }
        checks++;
    }

    @FunctionalInterface
    private interface ThrowingRunnable {
        /**
         * Executes one assertion step that may fail with a checked interruption.
         *
         * @throws InterruptedException if interrupted while awaiting a switch
         */
        void run() throws InterruptedException;
    }
}
