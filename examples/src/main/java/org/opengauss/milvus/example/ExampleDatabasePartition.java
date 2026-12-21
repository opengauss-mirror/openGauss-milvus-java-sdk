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

package org.opengauss.milvus.example;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.collection.request.ReleaseCollectionReq;
import io.milvus.v2.service.database.request.CreateDatabaseReq;
import io.milvus.v2.service.database.request.DescribeDatabaseReq;
import io.milvus.v2.service.database.request.DropDatabaseReq;
import io.milvus.v2.service.partition.request.CreatePartitionReq;
import io.milvus.v2.service.partition.request.DropPartitionReq;
import io.milvus.v2.service.partition.request.GetPartitionStatsReq;
import io.milvus.v2.service.partition.request.HasPartitionReq;
import io.milvus.v2.service.partition.request.ListPartitionsReq;
import io.milvus.v2.service.partition.request.LoadPartitionsReq;
import io.milvus.v2.service.partition.request.ReleasePartitionsReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryReq;

import org.opengauss.milvus.OpenGaussMilvusClient;

import java.util.Collections;
import java.util.List;

/**
 * Demonstrates logical database isolation, switching, explicit routing, and partition lifecycle.
 *
 * @since 0.1.0
 */
public final class ExampleDatabasePartition {
    private ExampleDatabasePartition() {
    }

    /**
     * Runs logical database and partition examples and cleans up all temporary resources.
     *
     * @param arguments unused command-line arguments
     * @throws InterruptedException if interrupted while switching logical databases
     */
    public static void main(String[] arguments) throws InterruptedException {
        String database = ExampleSupport.name("db");
        String collection = ExampleSupport.name("ns_items");
        try (OpenGaussMilvusClient client = ExampleSupport.client()) {
            client.createDatabase(CreateDatabaseReq.builder().databaseName(database).build());
            try {
                verifyDatabaseIsolation(client, database, collection);
                verifyPartitions(client, database, collection);
            } finally {
                client.useDatabase("default");
                client.dropCollection(DropCollectionReq.builder()
                        .databaseName(database).collectionName(collection).build());
                client.dropDatabase(DropDatabaseReq.builder().databaseName(database).build());
            }
        }
        ExampleSupport.output("Logical databases and explicit partitions: OK");
    }

    private static void verifyDatabaseIsolation(
            OpenGaussMilvusClient client, String database, String collection) throws InterruptedException {
        ExampleSupport.require(client.listDatabases().getDatabaseNames().contains(database),
                "New logical database must be listed");
        ExampleSupport.require(database.equals(client.describeDatabase(
                DescribeDatabaseReq.builder().databaseName(database).build()).getDatabaseName()),
                "describeDatabase returns logical database name");
        client.useDatabase(database);
        ExampleSupport.require(database.equals(client.currentUsedDatabase()),
                "currentUsedDatabase reflects active namespace");
        CreateCollectionReq schema = ExampleSupport.collection(
                collection, DataType.Int64, false, IndexParam.MetricType.L2);
        client.createCollection(schema);
        ExampleSupport.insertRows(client, collection, ExampleSupport.row(1L, "default_part", "[1,0]"));

        client.useDatabase("default");
        long routed = client.query(QueryReq.builder()
                .databaseName(database).collectionName(collection)
                .filter("id == 1").limit(1).build()).getQueryResults().size();
        ExampleSupport.require(routed == 1L, "Request-level databaseName routes without switching default");
    }

    private static void verifyPartitions(
            OpenGaussMilvusClient client, String database, String collection) throws InterruptedException {
        client.useDatabase(database);
        client.createPartition(CreatePartitionReq.builder()
                .collectionName(collection).partitionName("p1").build());
        ExampleSupport.require(client.hasPartition(HasPartitionReq.builder()
                .collectionName(collection).partitionName("p1").build()), "Partition p1 must exist");
        List<String> parts = client.listPartitions(ListPartitionsReq.builder()
                .collectionName(collection).build());
        ExampleSupport.require(parts.contains("_default") && parts.contains("p1"),
                "listPartitions includes _default and p1");
        client.insert(InsertReq.builder().collectionName(collection).partitionName("p1")
                .data(Collections.singletonList(ExampleSupport.row(2L, "in_p1", "[0,1]"))).build());
        ExampleSupport.require(client.getPartitionStats(GetPartitionStatsReq.builder()
                .collectionName(collection).partitionName("p1").build()).getNumOfEntities() == 1L,
                "Partition p1 has 1 entity");

        client.releaseCollection(ReleaseCollectionReq.builder().collectionName(collection).build());
        client.loadPartitions(LoadPartitionsReq.builder().collectionName(collection)
                .partitionNames(Collections.singletonList("p1")).build());
        ExampleSupport.require(client.query(QueryReq.builder().collectionName(collection)
                .partitionNames(Collections.singletonList("p1")).filter("id > 0").limit(5).build())
                .getQueryResults().size() == 1, "Partition-scoped query reads only p1");
        client.releasePartitions(ReleasePartitionsReq.builder().collectionName(collection)
                .partitionNames(Collections.singletonList("p1")).build());
        client.dropPartition(DropPartitionReq.builder().collectionName(collection).partitionName("p1").build());
    }
}
