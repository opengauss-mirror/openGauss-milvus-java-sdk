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

package org.opengauss.milvus.schema;

import com.google.gson.Gson;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;

import io.milvus.grpc.CollectionSchema;
import io.milvus.grpc.FunctionSchema;

import java.math.BigDecimal;
import java.util.Base64;

/**
 * The sole catalog boundary for format 10 collection definitions.
 */
final class CatalogDefinitionCodec {
    private static final Gson JSON = new Gson();
    private static final int FORMAT = 10;
    private static final int ENCODING_VERSION = 1;
    private static final int MAX_BYTES = 4 * 1024 * 1024;
    private static final String UNSUPPORTED_LAYOUT = "Unsupported collection storage layout";

    private CatalogDefinitionCodec() {}

    static CollectionDefinition decode(String contents) {
        try {
            JsonObject root = JSON.fromJson(contents, JsonObject.class);
            Checks.require(root != null && root.has("format") && integer(root.get("format")) == FORMAT,
                    UNSUPPORTED_LAYOUT);
            Checks.require(root.has("encodingVersion")
                    && integer(root.get("encodingVersion")) == ENCODING_VERSION,
                    UNSUPPORTED_LAYOUT);
            Checks.require(root.has("logicalSchema") && root.has("sql")
                    && root.get("logicalSchema").isJsonPrimitive()
                    && root.get("logicalSchema").getAsJsonPrimitive().isString()
                    && root.get("sql").isJsonObject(),
                    UNSUPPORTED_LAYOUT);
            String encoded = root.get("logicalSchema").getAsString();
            Checks.require(encoded.length() <= MAX_BYTES, "Collection schema is too large");
            CollectionSchema logical = CollectionSchema.parseFrom(Base64.getDecoder().decode(encoded));
            JsonObject sqlObject = root.getAsJsonObject("sql");
            Checks.require(!sqlObject.has("layoutVersion"), UNSUPPORTED_LAYOUT);
            SqlCollectionMetadata sql = JSON.fromJson(sqlObject, SqlCollectionMetadata.class);
            Checks.require(sql != null && sql.hasStorageMarker && sql.hasVisibility, UNSUPPORTED_LAYOUT);
            return CollectionDefinition.decoded(logical, sql);
        } catch (com.google.protobuf.InvalidProtocolBufferException | com.google.gson.JsonParseException
                | IllegalArgumentException | IllegalStateException
                | NullPointerException | ArithmeticException failure) {
            Checks.require(false, UNSUPPORTED_LAYOUT);
            throw new IllegalStateException(UNSUPPORTED_LAYOUT, failure);
        }
    }

    private static BigDecimal number(JsonElement value) {
        Checks.require(value != null && value.isJsonPrimitive() && value.getAsJsonPrimitive().isNumber(),
                UNSUPPORTED_LAYOUT);
        return value.getAsBigDecimal();
    }

    private static int integer(JsonElement value) {
        return number(value).intValueExact();
    }

    static String encode(CollectionDefinition value) {
        JsonObject root = new JsonObject();
        root.addProperty("format", FORMAT);
        root.addProperty("encodingVersion", ENCODING_VERSION);
        String encoded = Base64.getEncoder().encodeToString(value.logical().toByteArray());
        Checks.require(encoded.length() <= MAX_BYTES, "Collection schema is too large");
        root.addProperty("logicalSchema", encoded);
        root.add("sql", JSON.toJsonTree(value.sql()));
        return root.toString();
    }

    static void validateCollection(CollectionSchema logical) {
        Checks.require(logical.getFunctionsCount() <= 1, "At most one BM25 function is supported");
        for (FunctionSchema function : logical.getFunctionsList()) {
            Checks.require(function.getInputFieldNamesCount() == 1 && function.getOutputFieldNamesCount() == 1,
                    "BM25 requires one input and one output");
        }
    }
}
