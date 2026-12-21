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

import static org.opengauss.milvus.integration.PlanFixture.equal;
import static org.opengauss.milvus.integration.PlanFixture.hits;
import static org.opengauss.milvus.integration.PlanFixture.ids;
import static org.opengauss.milvus.integration.PlanFixture.reject;
import static org.opengauss.milvus.integration.PlanFixture.require;
import static org.opengauss.milvus.integration.PlanFixture.row;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.DescribeCollectionReq;
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.collection.request.ReleaseCollectionReq;
import io.milvus.v2.service.collection.request.RenameCollectionReq;
import io.milvus.v2.service.collection.response.DescribeCollectionResp;
import io.milvus.v2.service.database.request.CreateDatabaseReq;
import io.milvus.v2.service.database.request.DescribeDatabaseReq;
import io.milvus.v2.service.database.request.DropDatabaseReq;
import io.milvus.v2.service.database.response.DescribeDatabaseResp;
import io.milvus.v2.service.database.response.ListDatabasesResp;
import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.index.request.DescribeIndexReq;
import io.milvus.v2.service.index.request.DropIndexReq;
import io.milvus.v2.service.index.request.ListIndexesReq;
import io.milvus.v2.service.partition.request.DropPartitionReq;
import io.milvus.v2.service.partition.request.GetPartitionStatsReq;
import io.milvus.v2.service.partition.request.HasPartitionReq;
import io.milvus.v2.service.partition.request.ListPartitionsReq;
import io.milvus.v2.service.partition.request.LoadPartitionsReq;
import io.milvus.v2.service.partition.request.ReleasePartitionsReq;
import io.milvus.v2.service.utility.request.AlterAliasReq;
import io.milvus.v2.service.utility.request.CreateAliasReq;
import io.milvus.v2.service.utility.request.DescribeAliasReq;
import io.milvus.v2.service.utility.request.DropAliasReq;
import io.milvus.v2.service.utility.request.ListAliasesReq;
import io.milvus.v2.service.vector.request.DeleteReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.UpsertReq;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;

/**
 * Collection identity, logical databases and admission management.
 */
final class ManagementCases {
    private ManagementCases() {
        // Static acceptance cases only.
    }

    static void use(OpenGaussMilvusClient client, String database) throws InterruptedException {
        client.useDatabase(database);
    }

    static void cleanup(CleanupAction... operations) throws InterruptedException {
        Exception problem = null;
        for (CleanupAction action : operations) {
            try {
                action.run();
            } catch (InterruptedException | OpenGaussMilvusException failure) {
                if (problem == null) {
                    problem = failure;
                } else {
                    problem.addSuppressed(failure);
                }
            }
        }
        if (problem instanceof InterruptedException) {
            throw (InterruptedException) problem;
        }
        if (problem instanceof OpenGaussMilvusException) {
            throw (OpenGaussMilvusException) problem;
        }
    }

    static void alias(PlanFixture f, PlanFixture other) throws Exception {
        String alias = f.name + "_alias";
        String renamed = f.name + "_renamed";
        boolean[] hasOwnership = {false, false};
        try (PlanFixture a = f;
                PlanFixture b = other;
                AutoCloseable names = aliasCleanup(f, alias, renamed, hasOwnership)) {
            prepareAliasTargets(f, other);
            f.client.createAlias(CreateAliasReq.builder().collectionName(f.name).alias(alias).build());
            hasOwnership[0] = true;
            verifyAliasMetadata(f, alias);
            reject(
                    () ->
                            f.client.alterAlias(AlterAliasReq.builder().alias(alias)
                                            .collectionName(f.name + "_missing").build()));
            equal("amber vector",
                    f.query(f.observer, f.queryRequest("id == 11").collectionName(alias).build()).get(11L).get("text"),
                    "failed alias preserves A");
            f.client.renameCollection(RenameCollectionReq.builder().collectionName(f.name).newCollectionName(renamed)
                            .build());
            f.isCreated = false;
            hasOwnership[1] = true;
            equal("amber vector",
                    f.query(f.observer, f.queryRequest("id == 11").collectionName(alias).build()).get(11L).get("text"),
                    "alias follows rename");
            f.client.alterAlias(AlterAliasReq.builder().alias(alias).collectionName(other.name).build());
            equal("target B",
                    f.query(f.observer, f.queryRequest("id == 11").collectionName(alias).build()).get(11L).get("text"),
                    "alias retarget");
            f.client.dropAlias(DropAliasReq.builder().alias(alias).build());
            hasOwnership[0] = false;
            ids(f.query(f.observer, f.queryRequest("id > 0").collectionName(renamed).build()),
                    11L,
                    12L,
                    13L,
                    14L);
            ids(other.rows("id > 0"), 11L, 12L, 13L, 14L);
        }
    }

    static void databases(PlanFixture f) throws Exception {
        String a = f.name + "_a";
        String b = f.name + "_b";
        List<CleanupAction> hasOwnership = new ArrayList<>();
        try (PlanFixture ignored = f;
                AutoCloseable names = () -> cleanup(hasOwnership.toArray(new CleanupAction[0]))) {
            hasOwnership.add(() -> use(f.observer, "default"));
            for (String db : Arrays.asList(a, b)) {
                f.client.createDatabase(CreateDatabaseReq.builder().databaseName(db).build());
                hasOwnership.add(
                        () -> {
                            use(f.client, "default");
                            f.client.dropDatabase(DropDatabaseReq.builder().databaseName(db).build());
                        });
                use(f.client, db);
                f.client.createCollection(f.definition());
                hasOwnership.add(
                        0,
                        () -> {
                            use(f.client, db);
                            f.client.dropCollection(DropCollectionReq.builder().collectionName(f.name).build());
                        });
                f.insert(Collections.singletonList(row(11, "A", db, 1, 0)), null);
                f.index(IndexParam.MetricType.L2);
                f.load();
            }
            verifyDatabaseRouting(f, a, b);
        }
    }

    static void partitions(PlanFixture f) throws Exception {
        try (PlanFixture ignored = f) {
            f.prepare(IndexParam.MetricType.L2);
            require(f.client.hasPartition(HasPartitionReq.builder().collectionName(f.name)
                    .partitionName("p1").build()), "L03 has p1");
            equal(new HashSet<>(Arrays.asList("_default", "p1")), new HashSet<>(f.client.listPartitions(
                    ListPartitionsReq.builder().collectionName(f.name).build())), "L03 partition list");
            equal(2L, partitionCount(f, "_default"), "L03 initial default physical rows");
            equal(2L, partitionCount(f, "p1"), "L03 initial p1 physical rows");
            f.client.releaseCollection(ReleaseCollectionReq.builder().collectionName(f.name).build());
            f.client.loadPartitions(LoadPartitionsReq.builder().collectionName(f.name)
                            .partitionNames(Collections.singletonList("p1")).build());
            ids(f.rows("id > 0"), 13L, 14L);
            java.util.List<io.milvus.v2.service.vector.response.QueryResp.QueryResult> partialGet =
                    f.client.get(GetReq.builder().collectionName(f.name).ids(Arrays.asList(11L, 13L, 14L))
                            .outputFields(Collections.singletonList("text")).build()).getQueryResults();
            equal(2, partialGet.size(), "L03 partial-load get count");
            equal(new HashSet<>(Arrays.asList(13L, 14L)), new HashSet<>(Arrays.asList(
                    partialGet.get(0).getEntity().get("id"), partialGet.get(1).getEntity().get("id"))),
                    "L03 partial-load get keys");
            hits(f.search(f.searchRequest().build()), new long[] {13, 14}, new double[] {4, 5});
            reject(
                    () ->
                            f.query(f.client,
                                    f.queryRequest("id > 0").partitionNames(Collections.singletonList("_default"))
                                            .build()));
            reject(
                    () ->
                            f.client.dropPartition(DropPartitionReq.builder().collectionName(f.name)
                                            .partitionName("p1").build()));
            reject(
                    () ->
                            f.client.dropPartition(DropPartitionReq.builder().collectionName(f.name)
                                            .partitionName("_default").build()));
            ids(f.rows("id > 0"), 13L, 14L);
            f.insert(Collections.singletonList(row(15, "A", "unloaded default", 2, 0)), null);
            f.load();
            ids(f.rows("id > 0"), 11L, 12L, 13L, 14L, 15L);
            verifyPartitionMutations(f);
            f.client.releasePartitions(ReleasePartitionsReq.builder().collectionName(f.name)
                            .partitionNames(Collections.singletonList("p1")).build());
            f.client.dropPartition(DropPartitionReq.builder().collectionName(f.name).partitionName("p1").build());
            ids(f.rows("id > 0"), 11L, 12L, 15L);
        }
    }

    private static long partitionCount(PlanFixture f, String partition) {
        return f.client.getPartitionStats(GetPartitionStatsReq.builder().collectionName(f.name)
                .partitionName(partition).build()).getNumOfEntities();
    }

    static IndexParam vectorIndex(String field, IndexParam.MetricType metric) {
        return IndexParam.builder().fieldName(field).indexName(field + "_index").indexType(IndexParam.IndexType.FLAT)
                .metricType(metric).build();
    }

    static void multiVector(PlanFixture f) throws Exception {
        try (PlanFixture ignored = f) {
            CreateCollectionReq request = f.definition();
            request.getCollectionSchema().addField(AddFieldReq.builder().fieldName("b").dataType(DataType.FloatVector)
                                    .dimension(2).build());
            f.client.createCollection(request);
            f.isCreated = true;
            JsonObject r = row(11, "A", "two vectors", 1, 0);
            r.add("b", JsonParser.parseString("[0,1]"));
            f.insert(Collections.singletonList(r), null);
            f.client.createIndex(CreateIndexReq.builder().collectionName(f.name).indexParams(
                                    Collections.singletonList(vectorIndex("v", IndexParam.MetricType.L2))).build());
            reject(() -> f.load());
            reject(() -> f.rows("id > 0"));
            f.client.createIndex(CreateIndexReq.builder().collectionName(f.name).indexParams(
                                    Collections.singletonList(vectorIndex("b", IndexParam.MetricType.L2))).build());
            f.load();
            hits(f.search(f.searchRequest().annsField("v").build()),
                    new long[] {11},
                    new double[] {0});
            hits(f.search(f.searchRequest().annsField("b").build()),
                    new long[] {11},
                    new double[] {2});
            verifyAttachedIndexes(f, r);
            DescribeCollectionResp description = f.client.describeCollection(
                                    DescribeCollectionReq.builder().collectionName(f.name).build());
            equal(
                    new HashSet<>(Arrays.asList("v", "b")),
                    new HashSet<>(description.getVectorFieldNames()),
                    "both vector metadata");
        }
    }

    static void indexLifecycle(PlanFixture f) throws Exception {
        try (PlanFixture ignored = f) {
            f.prepare(IndexParam.MetricType.L2);
            Object listed = f.client.listIndexes(ListIndexesReq.builder().collectionName(f.name).build());
            equal(Collections.singletonList("v_index"), listed, "index listed");
            equal(listed,
                    f.client.listIndexes(ListIndexesReq.builder().collectionName(f.name).fieldName("v").build()),
                    "index field filter");
            io.milvus.v2.service.index.response.DescribeIndexResp metadata = f.client.describeIndex(
                                    DescribeIndexReq.builder().collectionName(f.name).indexName("v_index").build());
            equal(1, metadata.getIndexDescriptions().size(), "index description count");
            io.milvus.v2.service.index.response.DescribeIndexResp.IndexDesc item =
                    metadata.getIndexDescriptions().get(0);
            equal("v_index", item.getIndexName(), "index name");
            equal("v", item.getFieldName(), "index field");
            equal(IndexParam.MetricType.L2, item.getMetricType(), "index metric");
            equal(IndexParam.IndexType.FLAT, item.getIndexType(), "index type");
            equal("Finished", item.getIndexState().toString(), "index finished");
            f.client.releaseCollection(ReleaseCollectionReq.builder().collectionName(f.name).build());
            f.client.dropIndex(DropIndexReq.builder().collectionName(f.name).indexName("v_index").build());
            f.index(IndexParam.MetricType.IP);
            f.load();
            ids(f.rows("id > 0"), 11L, 12L, 13L, 14L);
            hits(f.search(f.searchRequest().build()),
                    new long[] {14, 11, 12, 13},
                    new double[] {3, 1, 0, -1});
        }
    }

    static void hnswBoundary(PlanFixture f, boolean isExplicit) throws Exception {
        try (PlanFixture ignored = f) {
            f.create();
            f.insert(Collections.singletonList(row(11, "A", "HNSW", 1, 0)), null);
            Map<String, Object> parameters = new LinkedHashMap<>();
            parameters.put("M", 48);
            if (isExplicit) {
                parameters.put("efConstruction", 48);
            }
            f.client.createIndex(CreateIndexReq.builder().collectionName(f.name).indexParams(
                                    Collections.singletonList(IndexParam.builder().fieldName("v")
                                                    .indexType(IndexParam.IndexType.HNSW)
                                                    .metricType(IndexParam.MetricType.L2).extraParams(parameters)
                                                    .build())).build());
            f.load();
            ids(f.rows("id > 0"), 11L);
            hits(f.search(f.searchRequest().build()), new long[] {11}, new double[] {0});
        }
    }

    static void invalidIndexes(PlanFixture f) throws Exception {
        try (PlanFixture ignored = f) {
            f.create();
            f.insert(Collections.singletonList(row(11, "A", "original", 1, 0)), null);
            List<IndexParam> invalid = Arrays.asList(IndexParam.builder().fieldName("v")
                                    .indexType(IndexParam.IndexType.BIN_FLAT).metricType(IndexParam.MetricType.HAMMING)
                                    .build(),
                            IndexParam.builder().fieldName("v").indexType(IndexParam.IndexType.HNSW)
                                    .metricType(IndexParam.MetricType.L2).extraParams(Collections.singletonMap("M", 0))
                                    .build(),
                            IndexParam.builder().fieldName("v").indexType(IndexParam.IndexType.IVF_FLAT)
                                    .metricType(IndexParam.MetricType.L2)
                                    .extraParams(Collections.singletonMap("nlist", 0)).build());
            for (IndexParam bad : invalid) {
                reject("L01.invalid-index",
                        () ->
                                f.client.createIndex(CreateIndexReq.builder().collectionName(f.name)
                                                .indexParams(Collections.singletonList(bad)).build()));
                equal(Collections.emptyList(),
                        f.client.listIndexes(ListIndexesReq.builder().collectionName(f.name).build()),
                        "invalid index no residue");
            }
            f.index(IndexParam.MetricType.L2);
            f.load();
            ids(f.rows("id > 0"), 11L);
            equal("original",
                    f.rows("id == 11").get(11L).get("text"),
                    "index failure preserves data");
        }
    }

    static void verifyAliasMetadata(PlanFixture f, String alias) throws Exception {
        DescribeCollectionResp description = f.client.describeCollection(
                                DescribeCollectionReq.builder().collectionName(alias).build());
        require(description.getAliases().contains(alias), "alias listed in description");
        io.milvus.v2.service.utility.response.ListAliasResp aliases = f.client.listAliases(
                ListAliasesReq.builder().collectionName(f.name).build());
        require(aliases.getAlias().contains(alias), "alias DTO list");
        equal(f.name, aliases.getCollectionName(), "alias DTO target");
        io.milvus.v2.service.utility.response.DescribeAliasResp aliasDescription = f.client.describeAlias(
                DescribeAliasReq.builder().alias(alias).build());
        equal(f.name, aliasDescription.getCollectionName(), "alias description target");
        equal(description.getDatabaseName(), aliasDescription.getDatabaseName(), "alias description database");
        String database = description.getDatabaseName();
        require(database != null && !database.isEmpty(), "alias database");
    }

    static void verifyDatabaseRouting(PlanFixture f, String a, String b) throws Exception {
        ListDatabasesResp listed = f.client.listDatabases();
        require(listed.getDatabaseNames().containsAll(Arrays.asList("default", a, b)),
                "databases listed");
        DescribeDatabaseResp described = f.client.describeDatabase(
                                DescribeDatabaseReq.builder().databaseName(a).build());
        equal(a, described.getDatabaseName(), "database description");
        require(described.getProperties() == null || described.getProperties().isEmpty(), "database empty properties");
        use(f.client, a);
        use(f.observer, a);
        equal(a, f.rows("id == 11").get(11L).get("text"), "independent A");
        reject(() -> use(f.client, a + "_missing"));
        equal(a,
                f.query(f.client, f.queryRequest("id == 11").build()).get(11L).get("text"),
                "failed switch preserves route");
        use(f.client, b);
        equal(b,
                f.query(f.client, f.queryRequest("id == 11").build()).get(11L).get("text"),
                "switch B");
        equal(a, f.rows("id == 11").get(11L).get("text"), "independent stays A");
        reject(() -> f.client.dropDatabase(DropDatabaseReq.builder().databaseName(a).build()));
        reject(
                () ->
                        f.client.dropDatabase(DropDatabaseReq.builder().databaseName("default").build()));
    }

    static void verifyPartitionMutations(PlanFixture f) throws Exception {
        f.insert(Collections.singletonList(row(11, "A", "p1 old", 1, 0)), "p1");
        f.client.upsert(UpsertReq.builder().collectionName(f.name).partitionName("p1")
                .data(Collections.singletonList(row(11, "A", "p1 updated", 1, 0))).build());
        equal("amber vector", f.query(f.observer, f.queryRequest("id == 11")
                .partitionNames(Collections.singletonList("_default")).build()).get(11L).get("text"),
                "L03 default same-key value preserved");
        equal("p1 updated", f.query(f.observer, f.queryRequest("id == 11")
                .partitionNames(Collections.singletonList("p1")).build()).get(11L).get("text"),
                "L03 upsert only p1");
        equal(4L, partitionCount(f, "p1"), "L03 upsert retains physical versions");
        f.insert(Collections.singletonList(row(11, "A", "p1 newest", 1, 0)), "p1");
        f.client.delete(DeleteReq.builder().collectionName(f.name).partitionName("p1")
                .ids(Collections.singletonList(11L)).build());
        equal(5L, partitionCount(f, "p1"), "L03 delete retains physical versions");
        ids(f.query(f.observer, f.queryRequest("id > 0")
                .partitionNames(Collections.singletonList("p1")).build()), 13L, 14L);
        equal(3L, partitionCount(f, "_default"), "L03 default rows unaffected");
    }

    static void verifyAttachedIndexes(PlanFixture f, JsonObject r) throws Exception {
        String attached = f.name + "_attached";
        CreateCollectionReq attachedRequest = f.definition();
        attachedRequest.setCollectionName(attached);
        attachedRequest.getCollectionSchema().addField(AddFieldReq.builder().fieldName("b")
                .dataType(DataType.FloatVector).dimension(2).build());
        attachedRequest.setIndexParams(Arrays.asList(vectorIndex("v", IndexParam.MetricType.L2),
                vectorIndex("b", IndexParam.MetricType.L2)));
        f.client.createCollection(attachedRequest);
        try {
            f.client.insert(InsertReq.builder().collectionName(attached)
                    .data(Collections.singletonList(r)).build());
            try (OpenGaussMilvusClient reopened = f.reconnect()) {
                equal(2, reopened.listIndexes(ListIndexesReq.builder().collectionName(attached).build()).size(),
                        "L02 attached indexes persist");
                equal(1, reopened.query(QueryReq.builder().collectionName(attached).filter("id == 11")
                        .limit(1).build()).getQueryResults().size(), "L02 reopened read");
            }
        } finally {
            f.client.dropCollection(DropCollectionReq.builder().collectionName(attached).build());
        }
    }

    static void prepareAliasTargets(PlanFixture f, PlanFixture other) throws Exception {
        f.prepare(IndexParam.MetricType.L2);
        other.prepare(IndexParam.MetricType.L2);
        other.client.upsert(UpsertReq.builder().collectionName(other.name)
                        .data(Collections.singletonList(row(11, "A", "target B", 1, 0))).build());
    }

    static AutoCloseable aliasCleanup(PlanFixture f, String alias, String renamed, boolean[] hasOwnership) {
        return () -> cleanup(
                () -> {
                    if (hasOwnership[0]) {
                        f.client.dropAlias(DropAliasReq.builder().alias(alias).build());
                    }
                },
                () -> {
                    if (hasOwnership[1]) {
                        f.client.dropCollection(DropCollectionReq.builder().collectionName(renamed).build());
                    }
                });
    }

    interface CleanupAction {
        /**
         * Executes an SDK cleanup operation, including interruptible route changes.
         *
         * @throws InterruptedException if route admission is interrupted
         */
        void run() throws InterruptedException;
    }
}
