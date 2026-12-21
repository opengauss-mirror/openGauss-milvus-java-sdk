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
import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import org.opengauss.milvus.schema.SchemaTest;

/**
 * Shared integration scalar fixtures.
 *
 * @since 0.1.0
 */
final class ScalarFixtures {
    private ScalarFixtures() {}

    static CreateCollectionReq schema(String name) {
        CreateCollectionReq request = SchemaTest.request(name, DataType.Int64, false);
        request.getCollectionSchema()
                .addField(AddFieldReq.builder().fieldName("age").dataType(DataType.Int64).build());
        request.getCollectionSchema()
                .addField(AddFieldReq.builder().fieldName("flag").dataType(DataType.Bool).build());
        request.getCollectionSchema()
                .addField(
                        AddFieldReq.builder()
                                .fieldName("optional")
                                .dataType(DataType.Int64)
                                .isNullable(true)
                                .build());
        return request;
    }

    static JsonObject row(long id, String title, long age, boolean hasFlag) {
        JsonObject row = InsertIT.row(id, title);
        row.addProperty("age", age);
        row.addProperty("flag", hasFlag);
        if (id == 2L) {
            row.add("embedding", com.google.gson.JsonParser.parseString("[3,4]"));
        }
        if (id > 2L) {
            row.addProperty("optional", 12L);
        }
        return row;
    }
}
