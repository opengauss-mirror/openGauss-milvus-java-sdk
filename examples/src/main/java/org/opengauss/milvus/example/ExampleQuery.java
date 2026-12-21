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

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import io.milvus.response.QueryResultsWrapper;
import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.GetCollectionStatsReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.QueryIteratorReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.FloatVec;

import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.iterator.OpenGaussQueryIterator;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Demonstrates primary-key get, scalar/template/JSON/ARRAY/dynamic filters, count(*)/stats,
 * and streaming pagination via OpenGaussQueryIterator.
 *
 * @since 0.1.0
 */
public final class ExampleQuery {
    private ExampleQuery() {
    }

    /**
     * Runs query, filtering, and query-iterator demonstrations on a disposable collection.
     *
     * @param arguments unused command-line arguments
     */
    public static void main(String[] arguments) {
        String name = ExampleSupport.name("query");
        try (ExampleSupport.Fixture fixture = ExampleSupport.fixture(name, schema(name))) {
            OpenGaussMilvusClient client = fixture.client;
            seed(client, name);
            verifyGetStatsAndScalarFilters(client, name);
            verifyJsonArrayAndDynamicFilters(client, name);
            verifyQueryIterator(client, name);
        }
        ExampleSupport.output("Query, scalar/JSON/ARRAY/dynamic filters and query iterator: OK");
    }

    private static CreateCollectionReq schema(String name) {
        CreateCollectionReq req = ExampleSupport.collection(
                name, DataType.VarChar, false, IndexParam.MetricType.L2);
        req.getCollectionSchema().setEnableDynamicField(true);
        req.getCollectionSchema().addField(AddFieldReq.builder()
                .fieldName("meta").dataType(DataType.JSON).build());
        req.getCollectionSchema().addField(AddFieldReq.builder()
                .fieldName("tags").dataType(DataType.Array)
                .elementType(DataType.VarChar).maxLength(32).maxCapacity(4).build());
        return req;
    }

    private static void seed(OpenGaussMilvusClient client, String name) {
        JsonObject first = ExampleSupport.row("k-1", "alpha", "[1,0]");
        first.add("meta", JsonParser.parseString("{\"tier\":\"gold\",\"score\":90}"));
        first.add("tags", JsonParser.parseString("[\"vector\",\"sql\"]"));
        first.addProperty("region", "east");
        JsonObject second = ExampleSupport.row("k-2", "beta'quote", "[0,1]");
        second.add("meta", JsonParser.parseString("{\"tier\":\"silver\",\"score\":40}"));
        second.add("tags", JsonParser.parseString("[\"graph\"]"));
        second.addProperty("region", "west");
        JsonObject third = ExampleSupport.row("k-3", "gamma", "[2,0]");
        third.add("meta", JsonParser.parseString("{\"tier\":\"gold\",\"score\":75}"));
        third.add("tags", JsonParser.parseString("[\"sql\"]"));
        third.addProperty("region", "east");
        ExampleSupport.insertRows(client, name, first, second, third);
    }

    private static void verifyGetStatsAndScalarFilters(OpenGaussMilvusClient client, String name) {
        ExampleSupport.require(client.get(GetReq.builder().collectionName(name)
                .ids(Arrays.<Object>asList("k-1", "missing")).build()).getQueryResults().size() == 1,
                "get matches existing VarChar key");
        ExampleSupport.require(client.getCollectionStats(GetCollectionStatsReq.builder()
                .collectionName(name).build()).getNumOfEntities() == 3L,
                "Collection stats reports 3 rows");
        Object count = client.query(QueryReq.builder().collectionName(name)
                .outputFields(Collections.singletonList("count(*)")).build())
                .getQueryResults().get(0).getEntity().get("count(*)");
        ExampleSupport.require(Long.valueOf(3L).equals(count), "count(*) equals 3");

        int templateHits = client.query(QueryReq.builder().collectionName(name)
                .filter("title == {t}")
                .filterTemplateValues(Collections.singletonMap("t", "beta'quote"))
                .limit(5).build()).getQueryResults().size();
        ExampleSupport.require(templateHits == 1, "Template parameter safely binds quotes");
    }

    private static void verifyJsonArrayAndDynamicFilters(OpenGaussMilvusClient client, String name) {
        int jsonHits = client.query(QueryReq.builder().collectionName(name)
                .filter("meta[\"tier\"] == \"gold\" and ARRAY_CONTAINS(tags, \"sql\") and region == \"east\"")
                .outputFields(Arrays.asList("id", "title"))
                .limit(10).build()).getQueryResults().size();
        ExampleSupport.require(jsonHits == 2, "JSON, ARRAY_CONTAINS and dynamic filter match 2 rows");

        int filteredSearch = client.search(SearchReq.builder().collectionName(name)
                .data(Collections.singletonList(new FloatVec(Arrays.asList(1F, 0F))))
                .filter("meta[\"score\"] >= 80").limit(5).build())
                .getSearchResults().get(0).size();
        ExampleSupport.require(filteredSearch == 1, "Filtered vector search returns 1 match");
    }

    private static void verifyQueryIterator(OpenGaussMilvusClient client, String name) {
        int total = 0;
        try (OpenGaussQueryIterator iterator = client.queryIterator(QueryIteratorReq.builder()
                .collectionName(name).batchSize(2).limit(-1)
                .outputFields(Collections.singletonList("id")).build())) {
            while (true) {
                List<QueryResultsWrapper.RowRecord> page = iterator.next();
                if (page.isEmpty()) {
                    break;
                }
                total += page.size();
            }
        }
        ExampleSupport.require(total == 3, "Query iterator streams all 3 rows");
    }
}
