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
 * The sole catalog boundary for shared collection definitions.
 */
final class CatalogDefinitionCodec {
    private static final Gson JSON = new Gson();
    private static final int FORMAT = 1;
    private static final int MAX_BYTES = 4 * 1024 * 1024;
    private static final String UNSUPPORTED_LAYOUT = "Unsupported collection storage layout";

    private CatalogDefinitionCodec() {}

    static CollectionDefinition decode(String contents) {
        try {
            Checks.catalogKeys(contents);
            JsonObject root = JSON.fromJson(contents, JsonObject.class);
            Checks.require(root != null && root.size() == 3 && root.has("format")
                            && integer(root.get("format")) == FORMAT,
                    UNSUPPORTED_LAYOUT);
            Checks.require(root.has("logicalSchema") && root.has("sql")
                    && root.get("logicalSchema").isJsonPrimitive()
                    && root.get("logicalSchema").getAsJsonPrimitive().isString()
                    && root.get("sql").isJsonObject(),
                    UNSUPPORTED_LAYOUT);
            String encoded = root.get("logicalSchema").getAsString();
            Checks.require(encoded.length() <= MAX_BYTES, "Collection schema is too large");
            byte[] schemaBytes = Base64.getDecoder().decode(encoded);
            CollectionSchema logical = CollectionSchema.parseFrom(schemaBytes);
            JsonObject sqlObject = root.getAsJsonObject("sql");
            Checks.require(encoded.equals(Base64.getEncoder().encodeToString(schemaBytes)),
                    UNSUPPORTED_LAYOUT);
            SqlCollectionMetadata sql = parseMetadata(sqlObject);
            return CollectionDefinition.decoded(logical, sql);
        } catch (com.google.protobuf.InvalidProtocolBufferException | com.google.gson.JsonParseException
                | IllegalArgumentException | IllegalStateException
                | NullPointerException | ArithmeticException failure) {
            Checks.require(false, UNSUPPORTED_LAYOUT);
            throw new IllegalStateException(UNSUPPORTED_LAYOUT, failure);
        }
    }

    private static SqlCollectionMetadata parseMetadata(JsonObject data) {
        Checks.require(data.size() == 6, UNSUPPORTED_LAYOUT);
        SqlCollectionMetadata sql = new SqlCollectionMetadata();
        JsonElement id = data.get("collectionId");
        Checks.require(id.getAsJsonPrimitive().isString() && id.getAsString().matches("[1-9][0-9]{0,18}"),
                UNSUPPORTED_LAYOUT);
        sql.collectionId = Long.parseLong(id.getAsString());
        sql.schemaRevision = integer(data.get("schemaRevision"));
        sql.nextFieldId = integer(data.get("nextFieldId"));
        int level = integer(data.get("consistencyLevel"));
        for (io.milvus.v2.common.ConsistencyLevel value : io.milvus.v2.common.ConsistencyLevel.values()) {
            if (value.getCode() == level) {
                sql.consistency = value;
            }
        }
        sql.partitions = new java.util.LinkedHashMap<>();
        data.get("partitions").getAsJsonObject().entrySet().forEach(entry -> {
            Checks.require(entry.getValue().getAsJsonPrimitive().isBoolean(), UNSUPPORTED_LAYOUT);
            sql.partitions.put(entry.getKey(), entry.getValue().getAsBoolean());
        });
        data.get("sparseCapacity").getAsJsonObject().entrySet().forEach(entry ->
                sql.sparseCapacity.put(entry.getKey(), integer(entry.getValue())));
        return sql;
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
        String encoded = Base64.getEncoder().encodeToString(value.logical().toByteArray());
        Checks.require(encoded.length() <= MAX_BYTES, "Collection schema is too large");
        root.addProperty("logicalSchema", encoded);
        SqlCollectionMetadata sql = value.sql();
        JsonObject metadata = new JsonObject();
        metadata.addProperty("collectionId", Long.toString(sql.collectionId));
        metadata.addProperty("schemaRevision", sql.schemaRevision);
        metadata.addProperty("nextFieldId", sql.nextFieldId);
        metadata.addProperty("consistencyLevel", sql.consistency.getCode());
        metadata.add("partitions", JSON.toJsonTree(sql.partitions));
        metadata.add("sparseCapacity", JSON.toJsonTree(sql.sparseCapacity));
        root.add("sql", metadata);
        return root.toString();
    }

    static void validateCollection(CollectionSchema logical) {
        Checks.require(logical.getFunctionsCount() <= 1, "At most one BM25 function is supported");
        long previous = 99;
        for (io.milvus.grpc.FieldSchema field : logical.getFieldsList()) {
            Checks.require(field.getFieldID() > previous, "Field identities must increase");
            previous = field.getFieldID();
            Checks.require(!field.getIsPartitionKey() && !field.getIsClusteringKey() && !field.getIsDynamic(),
                    "Unsupported stored field routing");
            Checks.require(field.getDefaultValue().getUnknownFields().asMap().isEmpty(),
                    "Unsupported stored default value");
        }
        for (FunctionSchema function : logical.getFunctionsList()) {
            Checks.require(function.getInputFieldNamesCount() == 1 && function.getOutputFieldNamesCount() == 1,
                    "BM25 requires one input and one output");
        }
    }
}
