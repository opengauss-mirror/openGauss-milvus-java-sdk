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

import com.google.gson.JsonNull;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.TruncateCollectionReq;
import io.milvus.v2.service.vector.request.DeleteReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.UpsertReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.InsertResp;
import io.milvus.v2.service.vector.response.UpsertResp;

import org.opengauss.milvus.OpenGaussMilvusClient;

import java.util.Arrays;
import java.util.Collections;
import java.util.Map;

/**
 * Demonstrates insert (manual and AutoID), full and partial upsert, JSON/ARRAY/dynamic/nullable
 * types, delete by IDs or template filter, and truncateCollection.
 *
 * @since 0.1.0
 */
public final class ExampleCrud {
    private ExampleCrud() {
    }

    /**
     * Runs CRUD, partial update, structured/dynamic/nullable types, and AutoID demonstrations.
     *
     * @param arguments unused command-line arguments
     */
    public static void main(String[] arguments) {
        verifyRichTypesAndMutations();
        verifyAutoIdInsertAndUpsert();
        ExampleSupport.output("CRUD, partial update, structured/dynamic/nullable types and AutoID: OK");
    }

    private static void verifyRichTypesAndMutations() {
        String name = ExampleSupport.name("crud");
        try (ExampleSupport.Fixture fixture = ExampleSupport.fixture(name, richSchema(name))) {
            OpenGaussMilvusClient client = fixture.client;
            JsonObject first = ExampleSupport.row(1L, "initial", "[1,0]");
            first.add("note", JsonNull.INSTANCE);
            first.add("numbers", JsonParser.parseString("[1,2]"));
            first.add("payload", JsonParser.parseString("{\"old\":true}"));
            first.addProperty("oldOnly", "preserved");
            JsonObject second = ExampleSupport.row(2L, "drop_target", "[0,1]");
            second.addProperty("note", "present");
            second.add("numbers", JsonParser.parseString("[3]"));
            second.add("payload", JsonParser.parseString("{\"k\":1}"));

            InsertResp inserted = client.insert(InsertReq.builder()
                    .collectionName(name).data(Arrays.asList(first, second)).build());
            ExampleSupport.require(inserted.getInsertCnt() == 2L, "Two rows inserted");
            verifyPartialAndArrayOps(client, name);
            verifyDynamicSearchMeta(client, name);
            verifyDeleteAndTruncate(client, name);
        }
    }

    private static CreateCollectionReq richSchema(String name) {
        CreateCollectionReq req = ExampleSupport.collection(
                name, DataType.Int64, false, IndexParam.MetricType.L2);
        req.getCollectionSchema().setEnableDynamicField(true);
        req.getCollectionSchema().addField(AddFieldReq.builder()
                .fieldName("flag").dataType(DataType.Bool).defaultValue(false).build());
        req.getCollectionSchema().addField(AddFieldReq.builder()
                .fieldName("note").dataType(DataType.VarChar).maxLength(64).isNullable(true).build());
        req.getCollectionSchema().addField(AddFieldReq.builder()
                .fieldName("numbers").dataType(DataType.Array)
                .elementType(DataType.Int64).maxCapacity(8).build());
        req.getCollectionSchema().addField(AddFieldReq.builder()
                .fieldName("payload").dataType(DataType.JSON).build());
        return req;
    }

    private static void verifyPartialAndArrayOps(OpenGaussMilvusClient client, String name) {
        JsonObject patch = new JsonObject();
        patch.addProperty("id", 1L);
        patch.addProperty("title", "updated");
        patch.add("payload", JsonParser.parseString("{\"new\":true}"));
        patch.addProperty("newOnly", true);
        client.upsert(UpsertReq.builder().collectionName(name).partialUpdate(true)
                .data(Collections.singletonList(patch)).build());

        applyArrayOp(client, name, UpsertReq.FieldPartialUpdateOp.OpType.ARRAY_APPEND, "[2,3]");
        applyArrayOp(client, name, UpsertReq.FieldPartialUpdateOp.OpType.ARRAY_REMOVE, "[2]");
        Map<String, Object> entity = client.get(GetReq.builder().collectionName(name)
                .ids(Collections.<Object>singletonList(1L))
                .outputFields(Collections.singletonList("*")).build())
                .getQueryResults().get(0).getEntity();
        ExampleSupport.require(Boolean.FALSE.equals(entity.get("flag")) && entity.get("note") == null,
                "Default false and nullable null preserved");
        ExampleSupport.require("preserved".equals(entity.get("oldOnly"))
                && Boolean.TRUE.equals(entity.get("newOnly")),
                "Dynamic keys merged while JSON payload replaced");
        ExampleSupport.require(Arrays.asList(1L, 3L).equals(entity.get("numbers")),
                "ARRAY append/remove preserved order");
    }

    private static void applyArrayOp(
            OpenGaussMilvusClient client, String name,
            UpsertReq.FieldPartialUpdateOp.OpType opType, String valuesJson) {
        JsonObject patch = new JsonObject();
        patch.addProperty("id", 1L);
        patch.add("numbers", JsonParser.parseString(valuesJson));
        UpsertReq.FieldPartialUpdateOp op = UpsertReq.FieldPartialUpdateOp.builder()
                .fieldName("numbers").opType(opType).build();
        client.upsert(UpsertReq.builder().collectionName(name).partialUpdate(true)
                .fieldOps(Collections.singletonList(op))
                .data(Collections.singletonList(patch)).build());
    }

    private static void verifyDynamicSearchMeta(OpenGaussMilvusClient client, String name) {
        Map<String, Object> hitEntity = client.search(SearchReq.builder().collectionName(name)
                .data(Collections.singletonList(new FloatVec(Arrays.asList(1F, 0F))))
                .limit(1).outputFields(Collections.singletonList("$meta")).build())
                .getSearchResults().get(0).get(0).getEntity();
        ExampleSupport.require(hitEntity.containsKey("oldOnly") || hitEntity.containsKey("$meta"),
                "Dynamic fields projected on search");
    }

    private static void verifyDeleteAndTruncate(OpenGaussMilvusClient client, String name) {
        long byFilter = client.delete(DeleteReq.builder().collectionName(name)
                .filter("title == {target}")
                .filterTemplateValues(Collections.singletonMap("target", "drop_target"))
                .build()).getDeleteCnt();
        ExampleSupport.require(byFilter == 1L, "Template filter deleted matching row");
        long byId = client.delete(DeleteReq.builder().collectionName(name)
                .ids(Collections.<Object>singletonList(1L)).build()).getDeleteCnt();
        ExampleSupport.require(byId == 1L, "ID delete retired remaining row");
        client.truncateCollection(TruncateCollectionReq.builder().collectionName(name).build());
    }

    private static void verifyAutoIdInsertAndUpsert() {
        String name = ExampleSupport.name("autoid");
        try (ExampleSupport.Fixture fixture = ExampleSupport.fixture(
                name, ExampleSupport.collection(name, DataType.Int64, true, IndexParam.MetricType.L2))) {
            OpenGaussMilvusClient client = fixture.client;
            InsertResp inserted = client.insert(InsertReq.builder().collectionName(name)
                    .data(Collections.singletonList(ExampleSupport.row("auto_v1", "[1,0]"))).build());
            Object generatedId = inserted.getPrimaryKeys().get(0);
            ExampleSupport.require(generatedId instanceof Long, "Generated primary key must be Long");
            long idValue = ((Long) generatedId).longValue();
            UpsertResp replaced = client.upsert(UpsertReq.builder().collectionName(name)
                    .data(Collections.singletonList(ExampleSupport.row(idValue, "auto_v2", "[0,1]"))).build());
            Object replacementId = replaced.getPrimaryKeys().get(0);
            ExampleSupport.require(replacementId instanceof Long && !generatedId.equals(replacementId),
                    "AutoID full upsert allocates a new primary key");
        }
    }
}
