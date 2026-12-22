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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.AddCollectionFieldReq;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.DescribeCollectionReq;
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.collection.request.DropCollectionFieldReq;
import io.milvus.v2.service.database.request.CreateDatabaseReq;
import io.milvus.v2.service.database.request.DropDatabaseReq;
import io.milvus.v2.service.partition.request.CreatePartitionReq;
import io.milvus.v2.service.utility.request.CreateAliasReq;
import io.milvus.v2.service.utility.request.DropAliasReq;
import io.milvus.v2.service.vector.request.DeleteReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryIteratorReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.UpsertReq;
import io.milvus.v2.service.vector.request.SearchIteratorReqV2;
import io.milvus.v2.service.vector.request.data.EmbeddedText;
import io.milvus.v2.service.vector.request.data.BinaryVec;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.SearchResp;

import org.opengauss.milvus.JdbcConnectionConfig;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.iterator.OpenGaussQueryIterator;
import org.opengauss.milvus.iterator.OpenGaussSearchIterator;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Keeps an SDK session alive across cross-language handover and lock barriers.
 *
 * @since 0.1.0
 */
public final class InteropRunner {
    private static final String TARGET = "articles";
    private static final String DOCS = "docs";
    private static final String PLAIN = "plain";
    private static final String PART = "archive";
    private static final String DB = "bridge";
    private static final String TERM = "database";

    private InteropRunner() {
    }

    /**
     * Reads one command per line from the paired integration driver.
     *
     * @param args unused
     * @throws Exception on input failure
     */
    public static void main(String[] args) throws Exception {
        try (OpenGaussMilvusClient client = open("writer");
                BufferedReader input = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
            String command;
            while ((command = input.readLine()) != null) {
                execute(client, command, input);
                System.out.println("PASS " + command);
            }
        }
    }

    private static OpenGaussMilvusClient open(String role) {
        String host = System.getenv("INTEROP_HOST");
        return new OpenGaussMilvusClient(JdbcConnectionConfig.builder()
                .url("jdbc:opengauss://" + host + "/" + System.getenv("INTEROP_DB"))
                .user("milvus_" + role)
                .password(System.getenv("INTEROP_" + role).toCharArray())
                .rootSchema(System.getenv("INTEROP_ROOT"))
                .build());
    }

    private static void execute(OpenGaussMilvusClient client, String command,
            BufferedReader input) throws InterruptedException, IOException {
        switch (command) {
            case "create":
                client.createDatabase(CreateDatabaseReq.builder().databaseName(DB).build());
                client.useDatabase(DB);
                create(client, DOCS);
                create(client, PLAIN);
                createVectors(client);
                client.createAlias(CreateAliasReq.builder().collectionName(DOCS).alias(TARGET).build());
                mutate(client, 1);
                break;
            case "binary-limit":
                byte[] bytes = new byte[83886080 / 8];
                bytes[bytes.length - 1] = (byte) 129;
                SearchResp.SearchResult binary = client.search(
                        SchemaDsl.singleVectorSearch("wide_bits", "v", new BinaryVec(bytes), 1))
                        .getSearchResults().get(0).get(0);
                assertEquals(1L, binary.getId());
                assertEquals(0F, binary.getScore(), 0F);
                client.dropCollection(DropCollectionReq.builder().collectionName("wide_bits").build());
                break;
            case "join":
                client.useDatabase(DB);
                break;
            case "read":
                read(client);
                try (OpenGaussMilvusClient reader = open("reader")) {
                    reader.useDatabase(DB);
                    read(reader);
                }
                break;
            case "cursor":
                cursor(client, input);
                break;
            case "mutate":
                mutate(client, 4);
                JsonObject patch = new JsonObject();
                patch.addProperty("id", 1L);
                patch.addProperty("label", "updated");
                client.upsert(UpsertReq.builder().collectionName("vectors").partialUpdate(true)
                        .data(Collections.singletonList(patch)).build());
                break;
            case PLAIN:
            case DOCS:
                insert(client, command, 11, "java");
                break;
            case "verify":
                verify(client);
                checkVectors(client, "updated");
                break;
            case "clean":
                client.dropAlias(DropAliasReq.builder().alias(TARGET).build());
                for (String name : Arrays.asList(PLAIN, DOCS, "vectors")) {
                    client.dropCollection(DropCollectionReq.builder().collectionName(name).build());
                }
                client.useDatabase("default");
                client.dropDatabase(DropDatabaseReq.builder().databaseName(DB).build());
                break;
            default:
                throw new IllegalArgumentException("Unknown command");
        }
    }

    private static void create(OpenGaussMilvusClient client, String name) {
        boolean isText = DOCS.equals(name);
        CreateCollectionReq.CollectionSchema schema = CreateCollectionReq.CollectionSchema.builder().build();
        schema.addField(SchemaDsl.int64Pk("id"));
        AddFieldReq body = SchemaDsl.varcharField("body", 256, isText);
        if (isText) {
            body.setAnalyzerParams(Collections.singletonMap("type", "standard"));
        }
        schema.addField(body);
        schema.addField(SchemaDsl.floatVecField("dense", 2));
        if (isText) {
            schema.addField(SchemaDsl.sparseVecField("words"));
            schema.addFunction(SchemaDsl.bm25Function("text_fn", "body", "words"));
        }
        client.createCollection(CreateCollectionReq.builder().collectionName(name).collectionSchema(schema).build());
        client.addCollectionField(AddCollectionFieldReq.builder().collectionName(name)
                .fieldName("extra").dataType(DataType.Int64).defaultValue(7L).build());
        client.dropCollectionField(DropCollectionFieldReq.builder().collectionName(name).fieldName("extra").build());
        client.createPartition(CreatePartitionReq.builder().collectionName(name).partitionName(PART).build());
        for (int length : new int[] {63, 64}) {
            client.createPartition(CreatePartitionReq.builder().collectionName(name)
                    .partitionName(String.join("", Collections.nCopies(length, "p"))).build());
        }
        java.util.Map<String, Object> parameters = new java.util.LinkedHashMap<>();
        parameters.put("M", 48);
        parameters.put("efConstruction", 48);
        String indexName = String.join("", Collections.nCopies(isText ? 64 : 63, "i"));
        client.createIndex(SchemaDsl.createIndexReq(name,
                SchemaDsl.hnswIndex("dense", indexName, IndexParam.MetricType.L2, parameters)));
        if (isText) {
            client.createIndex(SchemaDsl.createIndexReq(name, SchemaDsl.bm25Index("words", "idx_text", null)));
        }
        SchemaDsl.load(client, name);
    }

    private static JsonObject row(long id, String body) {
        JsonObject row = new JsonObject();
        row.addProperty("id", id);
        row.addProperty("body", body);
        row.add("dense", JsonParser.parseString(TERM.equals(body) ? "[1,0]" : "[0,1]"));
        return row;
    }

    private static void insert(OpenGaussMilvusClient client, String name, long id, String body) {
        client.insert(InsertReq.builder().collectionName(name).partitionName(PART)
                .data(Collections.singletonList(row(id, body))).build());
    }

    private static void mutate(OpenGaussMilvusClient client, long id) {
        for (long key = id; key < id + 3; key++) {
            insert(client, DOCS, key, "other");
        }
        client.upsert(UpsertReq.builder().collectionName(DOCS).partitionName(PART)
                .data(Collections.singletonList(row(id, TERM))).build());
        client.delete(DeleteReq.builder().collectionName(DOCS).ids(Collections.<Object>singletonList(id + 2)).build());
    }

    private static void verify(OpenGaussMilvusClient client) {
        for (String name : Arrays.asList(PLAIN, DOCS)) {
            assertRows(client, name, "id >= 10", Arrays.asList(10L, 11L));
        }
        assertRows(client, TARGET, "id > 0", Arrays.asList(1L, 2L, 4L, 5L, 10L, 11L));
    }

    private static void assertRows(OpenGaussMilvusClient client, String name, String filter, List<Long> ids) {
        List<Long> actual = new java.util.ArrayList<>();
        client.query(QueryReq.builder().collectionName(name).partitionNames(Collections.singletonList(PART))
                .filter(filter).outputFields(Collections.singletonList("id")).limit(20).build())
                .getQueryResults().forEach(item -> actual.add((Long) item.getEntity().get("id")));
        assertEquals(ids, actual);
    }

    private static void createVectors(OpenGaussMilvusClient client) {
        CreateCollectionReq.CollectionSchema schema = CreateCollectionReq.CollectionSchema.builder().build();
        schema.addField(SchemaDsl.int64Pk("id"));
        schema.addField(SchemaDsl.varcharField("label", 32, false));
        schema.addField(SchemaDsl.sparseVecField("weights"));
        schema.addField(AddFieldReq.builder().fieldName("half").dataType(DataType.Float16Vector)
                .dimension(2001).build());
        client.createCollection(CreateCollectionReq.builder().collectionName("vectors")
                .collectionSchema(schema).build());
        JsonObject row = new JsonObject();
        row.addProperty("id", 1L);
        row.addProperty("label", "original");
        JsonObject weights = new JsonObject();
        weights.addProperty("0", 0F);
        weights.addProperty("7", 2F);
        row.add("weights", weights);
        row.add("half", new com.google.gson.Gson().toJsonTree(new byte[4002]));
        client.insert(InsertReq.builder().collectionName("vectors").data(Collections.singletonList(row)).build());
        IndexParam sparse = IndexParam.builder().fieldName("weights").indexName("weight_idx")
                .indexType(IndexParam.IndexType.SPARSE_INVERTED_INDEX).metricType(IndexParam.MetricType.IP).build();
        client.createIndex(SchemaDsl.createIndexReq("vectors", sparse));
        client.createIndex(SchemaDsl.createIndexReq("vectors", SchemaDsl.hnswIndex(
                "half", "half_idx", IndexParam.MetricType.L2, Collections.emptyMap())));
        SchemaDsl.load(client, "vectors");
    }

    private static void checkVectors(OpenGaussMilvusClient client, String label) {
        java.util.Map<String, Object> row = client.get(GetReq.builder().collectionName("vectors")
                .ids(Collections.singletonList(1L)).outputFields(Arrays.asList("label", "weights")).build())
                .getQueryResults().get(0).getEntity();
        assertEquals(label, row.get("label"));
        java.util.SortedMap<?, ?> weights = java.util.SortedMap.class.cast(row.get("weights"));
        assertEquals(2, weights.size());
        assertEquals(Float.valueOf(0F), weights.get(0L));
        assertEquals(Float.valueOf(2F), weights.get(7L));
        FloatVec query = new FloatVec(Collections.nCopies(2001, 0F));
        SearchResp.SearchResult hit = client.search(SchemaDsl.singleVectorSearch("vectors", "half", query, 1))
                .getSearchResults().get(0).get(0);
        assertEquals(1L, hit.getId());
        assertEquals(0F, hit.getScore(), 0F);
    }

    private static void read(OpenGaussMilvusClient client) {
        checkVectors(client, "original");
        System.out.println("ID " + client.describeCollection(
                DescribeCollectionReq.builder().collectionName(TARGET).build()).getCollectionID());
        assertEquals(TERM, client.get(GetReq.builder().collectionName(TARGET).ids(Arrays.asList(1L, 3L))
                .outputFields(Collections.singletonList("body")).build()).getQueryResults().get(0)
                .getEntity().get("body"));
        assertRows(client, TARGET, "id > 0", Arrays.asList(1L, 2L));
        FloatVec vector = new FloatVec(Arrays.asList(1F, 0F));
        List<SearchResp.SearchResult> dense = client.search(
                SchemaDsl.singleVectorSearch(TARGET, "dense", vector, 2)).getSearchResults().get(0);
        assertOrder(dense);
        assertEquals(0F, dense.get(0).getScore(), 1e-6);
        assertEquals(2F, dense.get(1).getScore(), 1e-6);
        List<SearchResp.SearchResult> text = client.search(SchemaDsl.singleVectorSearch(
                TARGET, "words", new EmbeddedText(TERM), 2)).getSearchResults().get(0);
        assertEquals(1, text.size());
        assertEquals(1L, text.get(0).getId());
        assertTrue(text.get(0).getScore() > 0);
        List<SearchResp.SearchResult> hybrid = client.hybridSearch(
                SchemaDsl.denseTextRrfHybrid(TARGET, "dense", "words", TERM, 2)).getSearchResults().get(0);
        assertOrder(hybrid);
        assertEquals(2.0 / 61, hybrid.get(0).getScore(), 1e-6);
        iterate(client, vector);
    }

    private static void assertOrder(List<SearchResp.SearchResult> hits) {
        assertEquals(2, hits.size());
        assertEquals(1L, hits.get(0).getId());
        assertEquals(2L, hits.get(1).getId());
    }

    private static void cursor(OpenGaussMilvusClient client, BufferedReader input) throws IOException {
        try (OpenGaussQueryIterator query = client.queryIterator(QueryIteratorReq.builder()
                .collectionName(TARGET).batchSize(1).limit(-1).outputFields(Collections.singletonList("id")).build())) {
            assertEquals(1L, query.next().get(0).get("id"));
            System.out.println("READY cursor");
            assertEquals("resume", input.readLine());
            assertEquals(2L, query.next().get(0).get("id"));
            assertTrue(query.next().isEmpty());
        }
    }

    private static void iterate(OpenGaussMilvusClient client, FloatVec vector) {
        try (OpenGaussQueryIterator query = client.queryIterator(QueryIteratorReq.builder()
                .collectionName(TARGET).batchSize(1).limit(2).outputFields(Collections.singletonList("id")).build());
                OpenGaussSearchIterator search = client.searchIteratorV2(SearchIteratorReqV2.builder()
                        .collectionName(TARGET).vectorFieldName("dense").vectors(Collections.singletonList(vector))
                        .batchSize(1).limit(2).topK(2).build())) {
            for (long id = 1; id <= 2; id++) {
                assertEquals(id, query.next().get(0).get("id"));
                assertEquals(id, search.next().get(0).getId());
            }
            assertTrue(query.next().isEmpty());
            assertTrue(search.next().isEmpty());
        }
    }
}
