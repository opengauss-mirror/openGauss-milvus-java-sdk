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

import io.milvus.grpc.LoadState;
import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.AddCollectionFieldReq;
import io.milvus.v2.service.collection.request.AlterCollectionFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.DescribeCollectionReq;
import io.milvus.v2.service.collection.request.DropCollectionFieldReq;
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.collection.request.GetLoadStateReq;
import io.milvus.v2.service.collection.request.HasCollectionReq;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.collection.request.ReleaseCollectionReq;
import io.milvus.v2.service.collection.request.RenameCollectionReq;
import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.index.request.DescribeIndexReq;
import io.milvus.v2.service.index.request.DropIndexReq;
import io.milvus.v2.service.index.request.ListIndexesReq;
import io.milvus.v2.service.utility.request.AlterAliasReq;
import io.milvus.v2.service.utility.request.CreateAliasReq;
import io.milvus.v2.service.utility.request.DescribeAliasReq;
import io.milvus.v2.service.utility.request.DropAliasReq;
import io.milvus.v2.service.utility.request.FlushReq;
import io.milvus.v2.service.utility.request.ListAliasesReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.FloatVec;

import org.opengauss.milvus.OpenGaussMilvusClient;

import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Demonstrates collection lifecycle, FLAT and ANN indexes, aliases, rename, and field evolution.
 *
 * @since 0.1.0
 */
public final class ExampleCollection {
    private ExampleCollection() {
    }

    /**
     * Exercises schema management, index transitions, aliases, and field alterations.
     *
     * @param arguments unused command-line arguments
     */
    public static void main(String[] arguments) {
        String first = ExampleSupport.name("col_a");
        String second = ExampleSupport.name("col_b");
        String renamed = ExampleSupport.name("col_renamed");
        String alias = ExampleSupport.name("alias");
        try (OpenGaussMilvusClient client = ExampleSupport.client()) {
            verifyQuickCreate(client);
            client.createCollection(ExampleSupport.collection(first, DataType.Int64, false, null));
            client.createCollection(ExampleSupport.collection(second, DataType.Int64, false, IndexParam.MetricType.L2));
            String currentFirst = first;
            try {
                verifyIndexAndAnnLifecycle(client, first);
                verifyFieldEvolution(client, first);
                currentFirst = verifyAliasAndRename(client, first, second, renamed, alias);
            } finally {
                client.dropAlias(DropAliasReq.builder().alias(alias).build());
                dropIfPresent(client, currentFirst);
                dropIfPresent(client, second);
            }
        }
        ExampleSupport.output("Collection, ANN index, alias, rename and field evolution: OK");
    }

    private static void verifyQuickCreate(OpenGaussMilvusClient client) {
        String quick = ExampleSupport.name("quick");
        client.createCollection(CreateCollectionReq.builder()
                .collectionName(quick).dimension(2).primaryFieldName("id")
                .vectorFieldName("embedding").metricType("L2").enableDynamicField(false).build());
        try {
            ExampleSupport.require(client.hasCollection(HasCollectionReq.builder().collectionName(quick).build()),
                    "Quick collection must exist");
            ExampleSupport.require(client.listCollections().getCollectionNames().contains(quick),
                    "listCollections must include quick collection");
            ExampleSupport.require(client.describeCollection(
                    DescribeCollectionReq.builder().collectionName(quick).build()).getFieldNames().size() == 2,
                    "Quick schema has 2 fields");
        } finally {
            client.dropCollection(DropCollectionReq.builder().collectionName(quick).build());
        }
    }

    private static void verifyIndexAndAnnLifecycle(OpenGaussMilvusClient client, String name) {
        ExampleSupport.insertRows(client, name,
                ExampleSupport.row(1L, "near", "[1,0]"),
                ExampleSupport.row(2L, "far", "[3,4]"));
        client.flush(FlushReq.builder().collectionNames(Collections.singletonList(name)).build());
        client.createIndex(CreateIndexReq.builder().collectionName(name)
                .indexParams(Collections.singletonList(ExampleSupport.index(IndexParam.MetricType.L2))).build());
        client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
        GetLoadStateReq stateReq = GetLoadStateReq.builder().collectionName(name).build();
        ExampleSupport.require(client.getLoadStateV2(stateReq).getState() == LoadState.LoadStateLoaded,
                "Collection should be loaded");

        client.releaseCollection(ReleaseCollectionReq.builder().collectionName(name).build());
        client.dropIndex(DropIndexReq.builder().collectionName(name).fieldName("embedding").build());
        Map<String, Object> hnswParams = new LinkedHashMap<>();
        hnswParams.put("M", 8);
        hnswParams.put("efConstruction", 32);
        client.createIndex(CreateIndexReq.builder().collectionName(name)
                .indexParams(Collections.singletonList(IndexParam.builder()
                        .fieldName("embedding").indexName("idx_hnsw")
                        .indexType(IndexParam.IndexType.HNSW).metricType(IndexParam.MetricType.L2)
                        .extraParams(hnswParams).build())).build());
        client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
        ExampleSupport.require(client.listIndexes(ListIndexesReq.builder().collectionName(name).build())
                .contains("idx_hnsw"), "HNSW index must be listed");
        ExampleSupport.require(client.describeIndex(DescribeIndexReq.builder()
                .collectionName(name).indexName("idx_hnsw").build()).getIndexDescriptions().size() == 1,
                "HNSW index description expected");
        ExampleSupport.require(Long.valueOf(1L).equals(client.search(SearchReq.builder()
                .collectionName(name).annsField("embedding")
                .data(Collections.singletonList(new FloatVec(Arrays.asList(0F, 0F))))
                .limit(1).build()).getSearchResults().get(0).get(0).getId()),
                "HNSW search returns nearest row");
    }

    private static void verifyFieldEvolution(OpenGaussMilvusClient client, String name) {
        client.addCollectionField(AddCollectionFieldReq.builder()
                .collectionName(name).fieldName("note")
                .dataType(DataType.VarChar).maxLength(16).defaultValue("init").build());
        client.alterCollectionField(AlterCollectionFieldReq.builder()
                .collectionName(name).fieldName("note").property("max_length", "64").build());
        client.dropCollectionField(DropCollectionFieldReq.builder()
                .collectionName(name).fieldName("note").build());
    }

    private static String verifyAliasAndRename(
            OpenGaussMilvusClient client, String first, String second, String renamed, String alias) {
        client.createAlias(CreateAliasReq.builder().collectionName(first).alias(alias).build());
        ExampleSupport.require(first.equals(client.describeAlias(
                DescribeAliasReq.builder().alias(alias).build()).getCollectionName()),
                "Alias points to first collection");
        client.alterAlias(AlterAliasReq.builder().collectionName(second).alias(alias).build());
        ExampleSupport.require(client.listAliases(ListAliasesReq.builder().collectionName(second).build())
                .getAlias().contains(alias), "Alias retargeted to second collection");
        client.renameCollection(RenameCollectionReq.builder()
                .collectionName(first).newCollectionName(renamed).build());
        ExampleSupport.require(client.hasCollection(HasCollectionReq.builder().collectionName(renamed).build()),
                "Renamed collection must exist");
        return renamed;
    }

    private static void dropIfPresent(OpenGaussMilvusClient client, String name) {
        if (client.hasCollection(HasCollectionReq.builder().collectionName(name).build())) {
            client.dropCollection(DropCollectionReq.builder().collectionName(name).build());
        }
    }
}
