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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.exception.ErrorCode;
import io.milvus.v2.service.collection.request.AddCollectionFieldReq;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.utils.SchemaUtils;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.expression.FilterCompiler;
import org.opengauss.milvus.expression.SqlFilter;
import org.opengauss.milvus.index.IndexDefinition;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Verifies the shared Unicode field-name contract, filter lexer tokenization, and legacy compatibility.
 *
 * @since 0.1.0
 */
public class UnicodeFieldNameAndFilterTest {
    private static final List<String> VALID_VECTORS = Arrays.asList(
            "a",
            "id",
            "Title_1",
            "\u6807\u9898_1",
            "\u5411\u91cf\u5b57\u6bb5",
            "\u03b1\u03b2\u03b3_123",
            "android",
            "exists_1",
            "not_null",
            "\u00e9",
            "\uD840\uDC00_ext",
            repeat("a", 63),
            repeat("\u4e2d", 21));

    private static final List<String> INVALID_VECTORS = Arrays.asList(
            "",
            "_foo",
            "_",
            "_og_row_id",
            "1abc",
            "a b",
            "a.b",
            "a-b",
            "\u5b57\u6bb5\u3000\u540d",
            "\u5b57\u6bb5\uff0c\u540d",
            "\uff3ffoo",
            "\u5b57\u6bb5\uff01",
            "a\u0000b",
            "a\uD800b",
            repeat("a", 64),
            repeat("\u4e2d", 21) + "a",
            repeat("\u4e2d", 22),
            "and",
            "AND",
            "or",
            "Or",
            "not",
            "NOT",
            "in",
            "IN",
            "like",
            "Like",
            "is",
            "IS",
            "null",
            "NULL",
            "none",
            "None",
            "true",
            "TRUE",
            "false",
            "FALSE",
            "exists",
            "Exists");

    @Test
    public void acceptsValidUnicodeFieldNameVectors() {
        CollectionDefinition base = CollectionDefinition.fromRequest(
                SchemaTest.request("unicode_base", DataType.Int64, false));
        assertEquals("unicode_base", base.getName());

        for (String valid : VALID_VECTORS) {
            assertTrue("Expected valid field name: " + valid, Checks.isValidFieldName(valid));

            CreateCollectionReq req = buildSingleFieldRequest("unicode_create", valid, "\u5411\u91cf_1");
            CollectionDefinition created = CollectionDefinition.fromRequest(req);
            assertEquals(valid, created.field(valid).getName());

            IndexDefinition defaultIndex = IndexDefinition.from(
                    IndexParam.builder()
                            .fieldName("\u5411\u91cf_1")
                            .indexType(IndexParam.IndexType.FLAT)
                            .metricType(IndexParam.MetricType.L2)
                            .build(),
                    created);
            assertEquals("\u5411\u91cf_1", defaultIndex.getIndexName());

            AddCollectionFieldReq addReq = AddCollectionFieldReq.builder()
                    .collectionName(base.getName())
                    .fieldName(valid)
                    .dataType(DataType.VarChar)
                    .maxLength(32)
                    .isNullable(true)
                    .build();
            CollectionDefinition evolved =
                    base.withAddedField(SchemaUtils.convertFieldReqToFieldSchema(addReq));
            assertEquals(valid, evolved.field(valid).getName());
        }
    }

    @Test
    public void rejectsInvalidUnicodeFieldNameVectors() {
        CollectionDefinition base = CollectionDefinition.fromRequest(
                SchemaTest.request("unicode_base", DataType.Int64, false));

        for (String invalid : INVALID_VECTORS) {
            assertFalse("Expected invalid field name: " + invalid, Checks.isValidFieldName(invalid));

            CreateCollectionReq req = buildSingleFieldRequest("unicode_invalid", invalid, "vec");
            OpenGaussMilvusException createErr = assertThrows(
                    OpenGaussMilvusException.class, () -> CollectionDefinition.fromRequest(req));
            assertEquals(ErrorCode.INVALID_PARAMS, createErr.getErrorCode());

            AddCollectionFieldReq addReq = AddCollectionFieldReq.builder()
                    .collectionName(base.getName())
                    .fieldName(invalid)
                    .dataType(DataType.VarChar)
                    .maxLength(32)
                    .isNullable(true)
                    .build();
            OpenGaussMilvusException addErr = assertThrows(
                    OpenGaussMilvusException.class,
                    () -> base.withAddedField(SchemaUtils.convertFieldReqToFieldSchema(addReq)));
            assertEquals(ErrorCode.INVALID_PARAMS, addErr.getErrorCode());
        }
    }

    private static CreateCollectionReq buildSingleFieldRequest(
            String collectionName, String fieldName, String vectorName) {
        CreateCollectionReq.CollectionSchema schema =
                CreateCollectionReq.CollectionSchema.builder().enableDynamicField(false).build();
        schema.addField(AddFieldReq.builder()
                .fieldName("id".equals(fieldName) ? "pk_id" : "id")
                .dataType(DataType.Int64)
                .isPrimaryKey(true)
                .build());
        schema.addField(AddFieldReq.builder()
                .fieldName(fieldName)
                .dataType(DataType.VarChar)
                .maxLength(32)
                .isNullable(true)
                .build());
        schema.addField(AddFieldReq.builder()
                .fieldName(vectorName)
                .dataType(DataType.FloatVector)
                .dimension(2)
                .build());
        return CreateCollectionReq.builder()
                .collectionName(collectionName)
                .collectionSchema(schema)
                .build();
    }

    @Test
    public void filterCompilerTokenizesUnicodeAndLegacyFieldNames() {
        CreateCollectionReq.CollectionSchema schema =
                CreateCollectionReq.CollectionSchema.builder().enableDynamicField(false).build();
        schema.addField(AddFieldReq.builder()
                .fieldName("\u7f16\u53f7")
                .dataType(DataType.Int64)
                .isPrimaryKey(true)
                .build());
        schema.addField(AddFieldReq.builder()
                .fieldName("\u6807\u9898_1")
                .dataType(DataType.VarChar)
                .maxLength(64)
                .build());
        schema.addField(AddFieldReq.builder()
                .fieldName("\u03b1\u03b2\u03b3_123")
                .dataType(DataType.Int64)
                .build());
        schema.addField(AddFieldReq.builder()
                .fieldName("\uD840\uDC00_ext")
                .dataType(DataType.Int64)
                .build());
        schema.addField(AddFieldReq.builder()
                .fieldName("\u5411\u91cf_1")
                .dataType(DataType.FloatVector)
                .dimension(2)
                .build());
        CollectionDefinition definition = CollectionDefinition.fromRequest(
                CreateCollectionReq.builder().collectionName("unicode_filter").collectionSchema(schema).build());

        SqlFilter compiled = FilterCompiler.compile(
                definition,
                "\u6807\u9898_1 == \"\u6d4b\u8bd5\" and \u03b1\u03b2\u03b3_123 >= 10"
                        + " and \uD840\uDC00_ext == 5",
                Collections.emptyMap());
        assertEquals(Arrays.asList("\u6d4b\u8bd5", 10L, 5L), compiled.parameters());
        assertTrue(compiled.sql().contains("\"f101\""));
        assertTrue(compiled.sql().contains("\"f102\""));
        assertTrue(compiled.sql().contains("\"f103\""));
    }

    @Test
    public void preExistingLegacyFieldNamesRemainReadableAlterableAndFilterable() {
        io.milvus.grpc.CollectionSchema legacy = io.milvus.grpc.CollectionSchema.newBuilder()
                .setName("legacy_fields")
                .addFields(io.milvus.grpc.FieldSchema.newBuilder()
                        .setName("id")
                        .setFieldID(100)
                        .setIsPrimaryKey(true)
                        .setDataType(io.milvus.grpc.DataType.Int64))
                .addFields(io.milvus.grpc.FieldSchema.newBuilder()
                        .setName("_legacy")
                        .setFieldID(101)
                        .setNullable(true)
                        .setDataType(io.milvus.grpc.DataType.VarChar)
                        .addTypeParams(io.milvus.grpc.KeyValuePair.newBuilder()
                                .setKey("max_length").setValue("16")))
                .addFields(io.milvus.grpc.FieldSchema.newBuilder()
                        .setName("exists")
                        .setFieldID(102)
                        .setNullable(true)
                        .setDataType(io.milvus.grpc.DataType.Int64))
                .addFields(io.milvus.grpc.FieldSchema.newBuilder()
                        .setName("vec")
                        .setFieldID(103)
                        .setDataType(io.milvus.grpc.DataType.FloatVector)
                        .addTypeParams(io.milvus.grpc.KeyValuePair.newBuilder()
                                .setKey("dim").setValue("2")))
                .build();

        CollectionDefinition restored = CollectionDefinition.fromJson(
                CatalogDefinitionCodecTest.envelope(legacy, true));
        assertEquals("_legacy", restored.field("_legacy").getName());
        assertEquals("exists", restored.field("exists").getName());

        CollectionDefinition widened = restored.withMaxLength("_legacy", 64);
        assertEquals(64, widened.field("_legacy").getMaxLength());

        SqlFilter filter = FilterCompiler.compile(widened, "_legacy == \"ok\"", Collections.emptyMap());
        assertEquals(Collections.singletonList("ok"), filter.parameters());

        assertThrows(OpenGaussMilvusException.class, restored::validateForNewStorage);
        assertThrows(OpenGaussMilvusException.class, () -> Checks.fieldReference("_og_row_id"));
        assertThrows(OpenGaussMilvusException.class, () -> Checks.fieldReference("bad.name"));
    }

    private static String repeat(String value, int count) {
        return String.join("", Collections.nCopies(count, value));
    }
}
