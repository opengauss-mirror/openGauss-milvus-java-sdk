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

import org.opengauss.milvus.TestConnections;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import io.milvus.v2.common.ConsistencyLevel;
import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.collection.request.LoadCollectionReq;

import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.partition.request.CreatePartitionReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.InsertResp;
import io.milvus.v2.service.vector.response.QueryResp;
import io.milvus.v2.service.vector.response.SearchResp;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Properties;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.UUID;
import org.opengauss.milvus.OpenGaussMilvusClient;

/**
 * Shared F fixture and public DTO boundary, without SQL or a request language.
 */
final class PlanFixture implements AutoCloseable {
    final OpenGaussMilvusClient client;
    final OpenGaussMilvusClient observer;
    final String name = "plan_" + UUID.randomUUID().toString().replace("-", "");
    boolean isCreated;
    private final Properties connectionSettings;

    PlanFixture(Properties settings) {
        connectionSettings = new Properties();
        connectionSettings.putAll(settings);
        client = connect(settings);
        OpenGaussMilvusClient second;
        try {
            second = connect(settings);
        } catch (IllegalArgumentException | org.opengauss.milvus.OpenGaussMilvusException failure) {
            try {
                closeClient(client);
            } catch (org.opengauss.milvus.OpenGaussMilvusException cleanup) {
                failure.addSuppressed(cleanup);
            }
            throw failure;
        }
        observer = second;
    }

    OpenGaussMilvusClient reconnect() {
        return connect(connectionSettings);
    }

    CreateCollectionReq definition() {
        CreateCollectionReq.CollectionSchema schema =
                CreateCollectionReq.CollectionSchema.builder().enableDynamicField(false).build();
        schema.addField(AddFieldReq.builder().fieldName("id").dataType(DataType.Int64).isPrimaryKey(true).autoID(false)
                        .build());
        schema.addField(AddFieldReq.builder().fieldName("grp").dataType(DataType.VarChar).maxLength(8).build());
        schema.addField(AddFieldReq.builder().fieldName("text").dataType(DataType.VarChar).maxLength(64).build());
        schema.addField(AddFieldReq.builder().fieldName("v").dataType(DataType.FloatVector).dimension(2).build());
        return CreateCollectionReq.builder().collectionName(name).collectionSchema(schema).build();
    }

    void create() throws Exception {
        client.createCollection(definition());
        isCreated = true;
    }

    void prepare(IndexParam.MetricType metric) throws Exception {
        create();
        client.createPartition(CreatePartitionReq.builder().collectionName(name).partitionName("p1").build());
        insert(Arrays.asList(row(11, "A", "amber vector", 1, 0), row(12, "A", "cobalt graph", 0, 1)),
                null);
        insert(Arrays.asList(row(13, "B", "amber graph", -1, 0), row(14, "B", "quartz index", 3, 1)),
                "p1");
        index(metric);
        load();
    }

    void index(IndexParam.MetricType metric) throws Exception {
        client.createIndex(CreateIndexReq.builder().collectionName(name).indexParams(Collections.singletonList(
                                        IndexParam.builder().fieldName("v").indexName("v_index")
                                                .indexType(IndexParam.IndexType.FLAT).metricType(metric).build()))
                        .build());
    }

    void load() throws Exception {
        client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
    }

    static JsonObject row(long id, String group, String text, float x, float y) {
        JsonObject row = new JsonObject();
        row.addProperty("id", id);
        row.addProperty("grp", group);
        row.addProperty("text", text);
        JsonArray vector = new JsonArray();
        vector.add(x);
        vector.add(y);
        row.add("v", vector);
        return row;
    }

    InsertResp insert(List<JsonObject> rows, String partition) throws Exception {
        InsertReq.InsertReqBuilder request = InsertReq.builder().collectionName(name).data(rows);
        if (partition != null) {
            request.partitionName(partition);
        }
        return client.insert(request.build());
    }

    QueryReq.QueryReqBuilder queryRequest(String filter) {
        return QueryReq.builder().collectionName(name).filter(filter).limit(2000)
                .consistencyLevel(ConsistencyLevel.STRONG).outputFields(Arrays.asList("id", "grp", "text", "v"));
    }

    Map<Long, Map<String, Object>> query(OpenGaussMilvusClient backend, QueryReq request)
            throws Exception {
        QueryResp response = backend.query(request);
        Map<Long, Map<String, Object>> rows = new TreeMap<>();
        for (QueryResp.QueryResult row : response.getQueryResults()) {
            Map<String, Object> entity = row.getEntity();
            long id = number(entity.get("id")).longValue();
            require(rows.put(id, entity) == null, "duplicate visible id " + id);
        }
        return rows;
    }

    Map<Long, Map<String, Object>> rows(String filter) throws Exception {
        return query(observer, queryRequest(filter).build());
    }

    SearchReq.SearchReqBuilder searchRequest() {
        return SearchReq.builder().collectionName(name).annsField("v").limit(4)
                .consistencyLevel(ConsistencyLevel.STRONG).outputFields(Arrays.asList("grp", "text"))
                .data(Collections.singletonList(new FloatVec(Arrays.asList(1F, 0F))));
    }

    SearchResp search(SearchReq request) throws Exception {
        return client.search(request);
    }

    static Number number(Object value) {
        if (!(value instanceof Number)) {
            throw new AssertionError("Expected numeric DTO value: " + value);
        }
        return (Number) value;
    }

    static String text(Object value) {
        if (!(value instanceof String)) {
            throw new AssertionError("Expected text DTO value: " + value);
        }
        return (String) value;
    }

    static void require(boolean isSatisfied, String message) {
        if (!isSatisfied) {
            throw new AssertionError(message);
        }
    }

    static void equal(Object expected, Object actual, String message) {
        require(Objects.equals(expected, actual),
                message + ": expected=" + expected + ", actual=" + actual);
    }

    static void ids(Map<Long, ?> actual, Long... expected) {
        equal(new TreeSet<>(Arrays.asList(expected)), actual.keySet(), "visible keys");
    }

    static void hits(SearchResp response, long[] ids, double[] scores) {
        equal(1, response.getSearchResults().size(), "query groups");
        List<SearchResp.SearchResult> hits = response.getSearchResults().get(0);
        equal(ids.length, hits.size(), "hit count");
        for (int i = 0; i < ids.length; i++) {
            equal(ids[i], number(hits.get(i).getId()).longValue(), "rank " + i);
            require(Math.abs(scores[i] - hits.get(i).getScore().doubleValue()) <= 1e-5,
                    "score rank " + i);
        }
    }

    interface Action {
        /**
         * Executes an acceptance operation.
         *
         * @throws Exception if the operation fails
         */
        void run() throws Exception;
    }

    static void reject(Action operation) throws Exception {
        try {
            operation.run();
        } catch (ReflectiveOperationException failure) {
            throw failure;
        } catch (Exception expected) {
            return;
        }
        throw new AssertionError("request unexpectedly accepted");
    }

    static void closeClient(OpenGaussMilvusClient client) {
        client.close();
    }

    /**
     * Drops owned data and closes both clients, preserving cleanup failures.
     *
     * @throws org.opengauss.milvus.OpenGaussMilvusException if JDBC cleanup fails
     */
    @Override
    public void close() {
        org.opengauss.milvus.OpenGaussMilvusException problem = null;
        if (isCreated) {
            try {
                observer.dropCollection(DropCollectionReq.builder().collectionName(name).build());
            } catch (org.opengauss.milvus.OpenGaussMilvusException failure) {
                problem = failure;
            }
        }
        for (OpenGaussMilvusClient backend : Arrays.asList(observer, client)) {
            try {
                closeClient(backend);
            } catch (org.opengauss.milvus.OpenGaussMilvusException failure) {
                if (problem == null) {
                    problem = failure;
                } else {
                    problem.addSuppressed(failure);
                }
            }
        }
        if (problem != null) {
            throw problem;
        }
    }

    long physicalCount() throws Exception {
        io.milvus.v2.service.collection.response.GetCollectionStatsResp stats = observer.getCollectionStats(
                                io.milvus.v2.service.collection.request.GetCollectionStatsReq.builder()
                                        .collectionName(name).build());
        return stats.getNumOfEntities();
    }

    long queryCount() throws Exception {
        QueryResp result = observer.query(queryRequest("id > 0").outputFields(Collections.singletonList("count(*)"))
                                        .limit(0).offset(0).build());
        return number(result.getQueryResults().get(0).getEntity().get("count(*)")).longValue();
    }

    static Object expected(long id, String field) {
        int position = (int) id - 11;
        String[] texts = {"amber vector", "cobalt graph", "amber graph", "quartz index"};
        if (position < 0 || position >= 4) {
            throw new AssertionError("unknown F key " + id);
        }
        if ("text".equals(field)) {
            return texts[position];
        }
        if ("grp".equals(field)) {
            return position < 2 ? "A" : "B";
        }
        throw new AssertionError("unknown F field " + field);
    }

    static void reject(String label, Action operation) throws Exception {
        try {
            reject(operation);
        } catch (AssertionError failure) {
            throw new AssertionError(label + ": " + failure.getMessage(), failure);
        }
    }

    void observe(String id, Object value) {
        Map<String, Object> report = new LinkedHashMap<>();
        report.put("backend", "jdbc");
        report.put("id", id);
        report.put("status", "OBSERVATION");
        report.put("collection", name);
        report.put("value", value);
        ReportOutput.line(new Gson().toJson(report));
    }

    static OpenGaussMilvusClient connect(Properties values) {
        return TestConnections.client(org.opengauss.milvus.JdbcConnectionConfig.builder()
                        .url(values.getProperty("url")).user(values.getProperty("user"))
                        .password(values.getProperty("password").toCharArray())
                        .driverProperty("currentSchema", values.getProperty("schema")).build());
    }

    /**
     * A new first key makes a partial insert visible; counts also detect hidden versions.
     *
     * @param valid a valid existing row used to build a tentative new row
     * @param invalid the invalid row that must reject the entire batch
     * @throws Exception if verification or fixture access fails
     */
    void rejectAtomicInsert(JsonObject valid, JsonObject invalid) throws Exception {
        long tentativeKey = 9001L;
        Map<Long, Map<String, Object>> before = query(observer,
                        queryRequest("id > 0").outputFields(Collections.singletonList("*")).build());
        require(!before.containsKey(tentativeKey), "tentative key must be new");
        long count = queryCount();
        long physical = physicalCount();
        JsonObject tentative = valid.deepCopy();
        tentative.addProperty("id", tentativeKey);
        reject(() -> insert(Arrays.asList(tentative, invalid), null));
        ids(rows("id == " + tentativeKey));
        equal(before,
                query(observer,
                        queryRequest("id > 0").outputFields(Collections.singletonList("*")).build()),
                "invalid batch preserves visible values");
        equal(count, queryCount(), "invalid batch preserves query count");
        equal(physical, physicalCount(), "invalid batch preserves physical versions");
    }
}
