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

import io.milvus.v2.client.ConnectConfig;
import io.milvus.v2.client.MilvusClientV2;
import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.SearchResp;

import org.opengauss.milvus.OpenGaussMilvusClient;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.function.Function;

/**
 * Runs one unchanged business search over native or JDBC client method references.
 *
 * @since 0.1.0
 */
public final class ExampleMigration {
    private ExampleMigration() {}

    /**
     * Selects explicit native mode or the default JDBC environment without endpoint fallback.
     *
     * @param arguments optional --native
     */
    public static void main(String[] arguments) {
        ExampleSupport.require(
                arguments.length == 0 || (arguments.length == 1 && "--native".equals(arguments[0])),
                "Use optional --native");
        if (arguments.length == 1) {
            nativeBackend();
        } else {
            jdbcBackend();
        }
        ExampleSupport.output(
                "Migrated business search: key9007199254740993/title=target/L2=1: OK");
    }

    private static void jdbcBackend() {
        String name = ExampleSupport.name("migration");
        try (OpenGaussMilvusClient client = ExampleSupport.client()) {
            client.createCollection(
                    ExampleSupport.collection(
                            name, DataType.Int64, false, IndexParam.MetricType.L2));
            try {
                client.insert(rows(name));
                verifyBusiness(client::search, name);
            } finally {
                client.dropCollection(DropCollectionReq.builder().collectionName(name).build());
            }
        }
    }

    private static void nativeBackend() {
        String uri = System.getenv("MILVUS_URI");
        ExampleSupport.require(
                uri != null && !uri.isEmpty(), "MILVUS_URI is required for --native");
        ConnectConfig.ConnectConfigBuilder config = ConnectConfig.builder().uri(uri);
        String token = System.getenv("MILVUS_TOKEN");
        if (token != null && !token.isEmpty()) {
            config.token(token);
        }
        String name = ExampleSupport.name("migration");
        MilvusClientV2 client = new MilvusClientV2(config.build());
        try {
            client.createCollection(
                    ExampleSupport.collection(
                            name, DataType.Int64, false, IndexParam.MetricType.L2));
            try {
                client.insert(rows(name));
                verifyBusiness(client::search, name);
            } finally {
                client.dropCollection(DropCollectionReq.builder().collectionName(name).build());
            }
        } finally {
            client.close();
        }
    }

    private static InsertReq rows(String name) {
        return InsertReq.builder()
                .collectionName(name)
                .data(
                        Arrays.asList(
                                ExampleSupport.row(2L, "far", "[3,4]"),
                                ExampleSupport.row(9007199254740993L, "target", "[1,0]")))
                .build();
    }

    private static void verifyBusiness(Function<SearchReq, SearchResp> search, String collection) {
        List<SearchResp.SearchResult> hits =
                search.apply(
                                SearchReq.builder()
                                        .collectionName(collection)
                                        .annsField("embedding")
                                        .limit(1)
                                        .data(
                                                Collections.singletonList(
                                                        new FloatVec(Arrays.asList(0F, 0F))))
                                        .outputFields(Collections.singletonList("title"))
                                        .consistencyLevel(
                                                io.milvus.v2.common.ConsistencyLevel.STRONG)
                                        .build())
                        .getSearchResults()
                        .get(0);
        ExampleSupport.require(
                hits.size() == 1
                        && Long.valueOf(9007199254740993L).equals(hits.get(0).getId())
                        && "id".equals(hits.get(0).getPrimaryKey())
                        && "target".equals(hits.get(0).getEntity().get("title"))
                        && Float.compare(1F, hits.get(0).getScore()) == 0,
                "Same official request, primary key, projection and squared distance");
    }
}
