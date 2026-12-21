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
import static org.opengauss.milvus.integration.PlanFixture.number;
import static org.opengauss.milvus.integration.PlanFixture.text;
import static org.opengauss.milvus.integration.PlanFixture.row;

import com.google.gson.Gson;
import com.google.gson.JsonElement;
import com.google.gson.JsonNull;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.UpsertReq;
import io.milvus.v2.service.vector.response.GetResp;
import io.milvus.v2.service.vector.response.InsertResp;
import io.milvus.v2.service.vector.response.QueryResp;
import io.milvus.v2.service.vector.response.SearchResp;
import io.milvus.v2.service.vector.response.UpsertResp;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Typed variations of F for S01-S04. Each scenario owns a fresh collection.
 */
final class TypedCases {
    private TypedCases() {
        // Static acceptance cases only.
    }

    static void primaryKeys(PlanFixture f, DataType type, boolean isAuto) throws Exception {
        try (PlanFixture ignored = f) {
            CreateCollectionReq request = f.definition();
            CreateCollectionReq.FieldSchema key = request.getCollectionSchema().getFieldSchemaList().get(0);
            key.setDataType(type);
            key.setAutoID(isAuto);
            if (type == DataType.VarChar) {
                key.setMaxLength(64);
            }
            f.client.createCollection(request);
            f.isCreated = true;
            JsonObject first = row(9007199254740993L, "A", "first", 1, 0);
            JsonObject second = row(12, "A", "second", 0, 1);
            if (type == DataType.VarChar) {
                first.addProperty("id", "doc-11");
                second.addProperty("id", "doc-12");
            }
            if (isAuto) {
                first.remove("id");
                second.remove("id");
            }
            InsertResp inserted = f.insert(Arrays.asList(first, second), null);
            f.index(IndexParam.MetricType.L2);
            f.load();
            equal(2L, inserted.getInsertCnt(), "insert count");
            List<Object> keys = inserted.getPrimaryKeys();
            equal(2, keys.size(), "returned key count");
            require(!keys.get(0).equals(keys.get(1)), "distinct keys");
            if (!isAuto) {
                equal(
                        type == DataType.VarChar ? "doc-11" : 9007199254740993L,
                        keys.get(0),
                        "exact key");
            }
            GetResp read = f.client.get(GetReq.builder().collectionName(f.name).ids(keys)
                                            .outputFields(Arrays.asList("id", "text")).build());
            equal(2, read.getQueryResults().size(), "round trip count");
            Map<Object, String> actual = new HashMap<>();
            for (QueryResp.QueryResult r : read.getQueryResults()) {
                actual.put(r.getEntity().get("id"), text(r.getEntity().get("text")));
            }
            equal("first", actual.get(keys.get(0)), "first key round trip");
            equal("second", actual.get(keys.get(1)), "second key round trip");
        }
    }

    static void scalars(PlanFixture f) throws Exception {
        try (PlanFixture ignored = f) {
            createScalars(f);
            List<JsonObject> batch = new ArrayList<>();
            for (int i = 0; i < 2; i++) {
                JsonObject r = row(11 + i, "A", "", 1, 0);
                r.addProperty("s0", i == 0);
                r.addProperty("s1", i == 0 ? -128 : 127);
                r.addProperty("s2", -32768);
                r.addProperty("s3", 2147483647);
                r.addProperty("s4", 9007199254740993L);
                r.addProperty("s5", 1.5F);
                r.addProperty("s6", 1.0000000000001D);
                r.addProperty("utf8", "向量");
                r.add("optional", JsonNull.INSTANCE);
                if (i == 0) {
                    r.addProperty("empty", "");
                }
                batch.add(r);
            }
            f.insert(batch, null);
            Map<Long, Map<String, Object>> before = f.query(f.observer,
                            f.queryRequest("id > 0").outputFields(Collections.singletonList("*")).build());
            verifyScalars(before, batch);
            for (String defect : Arrays.asList("int8", "utf8", "id", "required")) {
                JsonObject r = batch.get(0).deepCopy();
                r.addProperty("id", 99L);
                if (defect.equals("int8")) {
                    r.addProperty("s1", 128);
                }
                if (defect.equals("utf8")) {
                    r.addProperty("utf8", "向量a");
                }
                if (defect.equals("id")) {
                    r.remove("id");
                }
                if (defect.equals("required")) {
                    r.remove("v");
                }
                f.rejectAtomicInsert(batch.get(1), r);
                equal(before,
                        f.query(f.observer,
                                f.queryRequest("id > 0").outputFields(Collections.singletonList("*")).build()),
                        "scalar batch atomic");
            }
        }
    }

    static void structured(PlanFixture f) throws Exception {
        try (PlanFixture ignored = f) {
            CreateCollectionReq request = f.definition();
            request.getCollectionSchema().setEnableDynamicField(true);
            request.getCollectionSchema().addField(AddFieldReq.builder().fieldName("meta").dataType(DataType.JSON)
                                    .build());
            request.getCollectionSchema().addField(AddFieldReq.builder().fieldName("tags").dataType(DataType.Array)
                                    .elementType(DataType.Int64).maxCapacity(3).build());
            f.client.createCollection(request);
            f.isCreated = true;
            f.index(IndexParam.MetricType.L2);
            f.load();
            List<JsonObject> rows = new ArrayList<>();
            for (int i = 0; i < 3; i++) {
                JsonObject r = row(11 + i, "A", "structured", 1, 0);
                r.add("meta",
                        JsonParser.parseString(
                                i == 0 ? "{\"labels\":[\"v\"],\"ok\":true}" : "{\"labels\":[]}"));
                r.add("tags", JsonParser.parseString(i == 0 ? "[1,2,2]" : "[2]"));
                if (i == 0) {
                    r.addProperty("source", "fixture");
                }
                if (i == 2) {
                    r.add("source", JsonNull.INSTANCE);
                }
                rows.add(r);
            }
            f.insert(rows, null);
            verifyStructuredProjection(f, rows);
            for (String filter
                : Arrays.asList("array_length(tags) == 3",
                            "array_contains(tags, 1)",
                            "json_contains(meta[\"labels\"], \"v\")",
                            "exists source")) {
                ids(f.query(f.observer,
                                f.queryRequest(filter).outputFields(Arrays.asList("id", "text")).build()),
                        11L);
            }
            verifyDynamicProjection(f);
            reject("Q02.array-length-scalar",
                    () -> f.query(f.client, f.queryRequest("array_length(id) == 1").build()));
            rejectStructuredWrites(f, rows);
        }
    }

    static void partial(PlanFixture f) throws Exception {
        try (PlanFixture ignored = f) {
            CreateCollectionReq request = f.definition();
            request.getCollectionSchema().addField(AddFieldReq.builder().fieldName("tags").dataType(DataType.Array)
                                    .elementType(DataType.Int64).maxCapacity(4).build());
            f.client.createCollection(request);
            f.isCreated = true;
            JsonObject initial = row(11, "A", "original", 1, 0);
            initial.add("tags", JsonParser.parseString("[1,2]"));
            f.insert(Collections.singletonList(initial), null);
            f.index(IndexParam.MetricType.L2);
            f.load();
            JsonObject patch = new JsonObject();
            patch.addProperty("id", 11);
            patch.addProperty("text", "patched");
            UpsertResp result = f.client.upsert(UpsertReq.builder().collectionName(f.name).partialUpdate(true)
                                            .data(Collections.singletonList(patch)).build());
            equal(1L, result.getUpsertCnt(), "partial count");
            equal(Collections.singletonList(11L), result.getPrimaryKeys(), "partial keys");
            Map<String, Object> entity = f.rows("id == 11").get(11L);
            equal("patched", entity.get("text"), "partial text");
            equal("A", entity.get("grp"), "partial group preserved");
            equal(Arrays.asList(1F, 0F), entity.get("v"), "partial vector preserved");
            JsonObject complete = row(12, "B", "isCreated", 0, 1);
            complete.add("tags", JsonParser.parseString("[3]"));
            f.client.upsert(UpsertReq.builder().collectionName(f.name).partialUpdate(true)
                            .data(Collections.singletonList(complete)).build());
            equal("isCreated", f.rows("id == 12").get(12L).get("text"), "partial new complete key");
            arrayPatch(f, "ARRAY_APPEND", "[2,3]");
            equal(Arrays.asList(1L, 2L, 2L, 3L), readTags(f), "array append");
            arrayPatch(f, "ARRAY_REMOVE", "[2]");
            equal(Arrays.asList(1L, 3L), readTags(f), "array remove all matching values");
            rejectPartialUpdates(f);
        }
    }

    static Map<Long, Map<String, Object>> allTyped(PlanFixture f) throws Exception {
        return f.query(f.observer,
                f.queryRequest("id > 0").outputFields(Collections.singletonList("*")).build());
    }

    static Object readTags(PlanFixture f) throws Exception {
        return allTyped(f).get(11L).get("tags");
    }

    static void arrayPatch(PlanFixture f, String operation, String values) throws Exception {
        JsonObject patch = new JsonObject();
        patch.addProperty("id", 11);
        patch.add("tags", JsonParser.parseString(values));
        f.client.upsert(UpsertReq.builder().collectionName(f.name).partialUpdate(true)
                        .data(Collections.singletonList(patch)).fieldOps(Collections.singletonList(
                                        UpsertReq.FieldPartialUpdateOp.builder().fieldName("tags").opType(
                                                        UpsertReq.FieldPartialUpdateOp.OpType.valueOf(operation))
                                                .build())).build());
    }

    static void createScalars(PlanFixture f) throws Exception {
        CreateCollectionReq request = f.definition();
        DataType[] types = {
            DataType.Bool,
            DataType.Int8,
            DataType.Int16,
            DataType.Int32,
            DataType.Int64,
            DataType.Float,
            DataType.Double
        };
        for (int i = 0; i < types.length; i++) {
            request.getCollectionSchema().addField(AddFieldReq.builder().fieldName("s" + i).dataType(types[i])
                                    .build());
        }
        request.getCollectionSchema().addField(AddFieldReq.builder().fieldName("utf8").dataType(DataType.VarChar)
                                .maxLength(6).build());
        request.getCollectionSchema().addField(AddFieldReq.builder().fieldName("empty").dataType(DataType.VarChar)
                                .maxLength(6).defaultValue("").build());
        request.getCollectionSchema().addField(AddFieldReq.builder().fieldName("zero").dataType(DataType.Int64)
                                .defaultValue(0L).build());
        request.getCollectionSchema().addField(AddFieldReq.builder().fieldName("off").dataType(DataType.Bool)
                                .defaultValue(false).build());
        request.getCollectionSchema().addField(AddFieldReq.builder().fieldName("optional").dataType(DataType.Int64)
                                .isNullable(true).build());
        f.client.createCollection(request);
        f.isCreated = true;
        f.index(IndexParam.MetricType.L2);
        f.load();
    }

    static void verifyScalars(Map<Long, Map<String, Object>> before, List<JsonObject> batch) {
        ids(before, 11L, 12L);
        for (int i = 0; i < 2; i++) {
            Map<String, Object> actual = before.get(11L + i);
            for (String field
                : Arrays.asList("grp", "text", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "utf8")) {
                JsonElement expected = batch.get(i).get(field);
                JsonElement value = new Gson().toJsonTree(actual.get(field));
                if (Arrays.asList("s1", "s2", "s3", "s4").contains(field)) {
                    equal(expected.getAsLong(),
                            number(actual.get(field)).longValue(),
                            "integer " + field);
                } else if (expected.getAsJsonPrimitive().isNumber()) {
                    require(Math.abs(expected.getAsDouble() - value.getAsDouble()) < 1e-12,
                            "scalar " + field);
                } else {
                    equal(expected, value, "scalar " + field);
                }
            }
            equal("", actual.get("empty"), "empty default/explicit");
            equal(false, actual.get("off"), "false default");
            equal(0L, number(actual.get("zero")).longValue(), "zero default");
            require(actual.containsKey("optional") && actual.get("optional") == null,
                    "explicit null");
        }
    }

    static void verifyStructuredProjection(PlanFixture f, List<JsonObject> rows) throws Exception {
        for (List<String> projection
                : Arrays.asList(Arrays.asList("id", "meta", "tags", "source"),
                        Collections.singletonList("*"))) {
            Map<Long, Map<String, Object>> actual = f.query(f.observer,
                            f.queryRequest("id > 0").outputFields(projection).build());
            ids(actual, 11L, 12L, 13L);
            for (int i = 0; i < 3; i++) {
                Map<String, Object> entity = actual.get(11L + i);
                equal(rows.get(i).get("meta"),
                        new Gson().toJsonTree(entity.get("meta")),
                        "JSON");
                equal(rows.get(i).get("tags"),
                        new Gson().toJsonTree(entity.get("tags")),
                        "array order/repetition");
            }
            equal("fixture", actual.get(11L).get("source"), "dynamic value");
            require(!actual.get(12L).containsKey("source"), "dynamic missing omitted");
            require(actual.get(13L).containsKey("source")
                            && actual.get(13L).get("source") == null,
                    "dynamic null retained");
        }
    }

    static void verifyDynamicProjection(PlanFixture f) throws Exception {
        Map<Long, Map<String, Object>> meta = f.query(f.observer,
                        f.queryRequest("id > 0").outputFields(Arrays.asList("id", "$meta")).build());
        // Query/Get expand dynamic fields; Search retains the $meta container.
        equal("fixture", meta.get(11L).get("source"), "query meta expands source");
        require(!meta.get(12L).containsKey("source"), "query meta omits missing source");
        require(meta.get(13L).containsKey("source") && meta.get(13L).get("source") == null,
                "query meta preserves explicit null");
        for (Map<String, Object> entity : meta.values()) {
            require(!entity.containsKey("$meta"), "query meta must be expanded");
        }
        SearchResp searchMeta = f.search(f.searchRequest().filter("id == 11")
                                .outputFields(Collections.singletonList("$meta")).limit(1).build());
        hits(searchMeta, new long[] {11}, new double[] {0});
        Map<String, Object> searchEntity = searchMeta.getSearchResults().get(0).get(0).getEntity();
        equal(JsonParser.parseString("{\"source\":\"fixture\"}"),
                new Gson().toJsonTree(searchEntity.get("$meta")),
                "search meta retains container");
        require(!searchEntity.containsKey("source"), "search meta must not expand source");
    }

    static void rejectPartialUpdates(PlanFixture f) throws Exception {
        JsonObject incomplete = new JsonObject();
        incomplete.addProperty("id", 99);
        incomplete.addProperty("grp", "A");
        incomplete.addProperty("text", "missing vector");
        incomplete.add("tags", JsonParser.parseString("[]"));
        Map<Long, Map<String, Object>> before = allTyped(f);
        long count = f.queryCount();
        long physical = f.physicalCount();
        reject(
                () ->
                        f.client.upsert(UpsertReq.builder().collectionName(f.name).partialUpdate(true)
                                        .data(Collections.singletonList(incomplete)).build()));
        equal(before, allTyped(f), "incomplete new key unchanged");
        equal(count, f.queryCount(), "incomplete new count");
        equal(physical, f.physicalCount(), "incomplete new physical");
        reject(() -> arrayPatch(f, "ARRAY_APPEND", "[4,5,6]"));
        equal(before, allTyped(f), "append capacity atomic");
        equal(count, f.queryCount(), "append query count");
        equal(physical, f.physicalCount(), "append physical count");
    }

    static void rejectStructuredWrites(PlanFixture f, List<JsonObject> rows) throws Exception {
        Map<Long, Map<String, Object>> before = f.query(f.observer,
                        f.queryRequest("id > 0").outputFields(Collections.singletonList("*")).build());
        for (String bad : Arrays.asList("[1,2,3,4]", "[\"wrong\"]")) {
            JsonObject r = rows.get(0).deepCopy();
            r.addProperty("id", 99L);
            r.add("tags", JsonParser.parseString(bad));
            f.rejectAtomicInsert(rows.get(1), r);
            equal(before,
                    f.query(f.observer,
                            f.queryRequest("id > 0").outputFields(Collections.singletonList("*")).build()),
                    "array failure atomic");
        }
    }
}
