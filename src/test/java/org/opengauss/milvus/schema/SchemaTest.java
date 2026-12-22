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
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.fail;

import io.milvus.v2.common.ConsistencyLevel;
import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.AddCollectionFieldReq;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.utils.SchemaUtils;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;

import java.util.Collections;

/**
 * Schema validation and stable storage identity tests.
 *
 * @since 0.1.0
 */
public class SchemaTest {
    private static final String MAX_FIELD_NAME = String.join("", Collections.nCopies(63, "a"));

    @Test
    public void varcharRejectsVectorAndArrayParametersBeforeCatalogWrite() {
        CreateCollectionReq request = request("field_params", DataType.Int64, false);
        CreateCollectionReq.FieldSchema title = request.getCollectionSchema().getFieldSchemaList().get(2);
        title.setDimension(7);
        assertThrows(OpenGaussMilvusException.class, () -> CollectionDefinition.fromRequest(request));
        title.setDimension(null);
        title.setMaxCapacity(8);
        assertThrows(OpenGaussMilvusException.class, () -> CollectionDefinition.fromRequest(request));
        title.setMaxCapacity(null);
        title.setElementType(DataType.Int64);
        assertThrows(OpenGaussMilvusException.class, () -> CollectionDefinition.fromRequest(request));
    }

    @Test
    public void explicitSchemaLimitsFieldNamesWhilePreservingLongCollectionNames() {
        String collectionName = String.join("", Collections.nCopies(255, "c"));
        CreateCollectionReq request = request(collectionName, DataType.Int64, false);
        request.getCollectionSchema().addField(
                AddFieldReq.builder().fieldName(MAX_FIELD_NAME).dataType(DataType.Int64).build());
        CollectionDefinition definition = CollectionDefinition.fromRequest(request);
        assertEquals(collectionName, definition.getName());
        assertEquals(MAX_FIELD_NAME, definition.field(MAX_FIELD_NAME).getName());

        CreateCollectionReq.FieldSchema field =
                request.getCollectionSchema().getFieldSchemaList().get(3);
        field.setName(MAX_FIELD_NAME + "a");
        OpenGaussMilvusException failure = assertThrows(
                OpenGaussMilvusException.class, () -> CollectionDefinition.fromRequest(request));
        assertEquals("not_started", failure.getCommitOutcome());

        field.setName("\u00e9");
        CollectionDefinition unicode = CollectionDefinition.fromRequest(request);
        assertEquals("\u00e9", unicode.field("\u00e9").getName());

        field.setName("_leading_underscore");
        assertThrows(OpenGaussMilvusException.class, () -> CollectionDefinition.fromRequest(request));
        field.setName("AND");
        assertThrows(OpenGaussMilvusException.class, () -> CollectionDefinition.fromRequest(request));
    }

    @Test
    public void quickCreateRejectsVectorFieldNamesOverTheSameLimit() {
        CreateCollectionReq request = CreateCollectionReq.builder()
                .collectionName("quick_field_length")
                .dimension(2)
                .vectorFieldName(MAX_FIELD_NAME)
                .build();
        CollectionDefinition definition = CollectionDefinition.fromRequest(request);
        assertEquals(MAX_FIELD_NAME, definition.field(MAX_FIELD_NAME).getName());

        request.setVectorFieldName(MAX_FIELD_NAME + "a");
        assertThrows(OpenGaussMilvusException.class, () -> CollectionDefinition.fromRequest(request));
    }

    @Test
    public void addingAFieldUsesTheSameNameLimit() {
        CollectionDefinition definition = CollectionDefinition.fromRequest(
                request("add_field_length", DataType.Int64, false));
        AddCollectionFieldReq request =
                AddCollectionFieldReq.builder()
                        .collectionName(definition.getName())
                        .fieldName(MAX_FIELD_NAME)
                        .dataType(DataType.Int64)
                        .isNullable(true)
                        .build();
        CollectionDefinition evolved =
                definition.withAddedField(SchemaUtils.convertFieldReqToFieldSchema(request));
        assertEquals(MAX_FIELD_NAME, evolved.field(MAX_FIELD_NAME).getName());

        request.setFieldName(MAX_FIELD_NAME + "a");
        assertThrows(
                OpenGaussMilvusException.class,
                () -> definition.withAddedField(SchemaUtils.convertFieldReqToFieldSchema(request)));
    }

    @Test
    public void persistedSchemasKeepPreviouslyAcceptedFieldNames() {
        CollectionDefinition restored = CollectionDefinition.fromJson(persistedEnvelope(MAX_FIELD_NAME));
        assertEquals(MAX_FIELD_NAME, restored.field(MAX_FIELD_NAME).getName());

        String longName = MAX_FIELD_NAME + "a";
        CollectionDefinition persistedLong = CollectionDefinition.fromJson(persistedEnvelope(longName));
        assertEquals(longName, persistedLong.field(longName).getName());
        assertThrows(OpenGaussMilvusException.class, persistedLong::validateForNewStorage);

        String previousMaximum = String.join("", Collections.nCopies(255, "a"));
        CollectionDefinition longestDefinition = CollectionDefinition.fromJson(persistedEnvelope(previousMaximum));
        assertEquals(previousMaximum, longestDefinition.field(previousMaximum).getName());
        assertThrows(OpenGaussMilvusException.class,
                () -> CollectionDefinition.fromJson(persistedEnvelope(previousMaximum + "a")));
    }

    private static String persistedEnvelope(String vectorFieldName) {
        io.milvus.grpc.CollectionSchema logical = io.milvus.grpc.CollectionSchema.newBuilder()
                .setName("persisted_names")
                .addFields(io.milvus.grpc.FieldSchema.newBuilder()
                        .setName("id").setFieldID(100).setIsPrimaryKey(true)
                        .setDataType(io.milvus.grpc.DataType.Int64))
                .addFields(io.milvus.grpc.FieldSchema.newBuilder()
                        .setName(vectorFieldName).setFieldID(101)
                        .setDataType(io.milvus.grpc.DataType.FloatVector)
                        .addTypeParams(io.milvus.grpc.KeyValuePair.newBuilder()
                                .setKey("dim").setValue("2")))
                .build();
        return CatalogDefinitionCodecTest.envelope(logical, true);
    }

    @Test
    public void allOfficialConsistencyLevelsRoundTrip() {
        for (ConsistencyLevel consistency : ConsistencyLevel.values()) {
            CreateCollectionReq request = request("consistent_schema", DataType.Int64, false);
            request.setConsistencyLevel(consistency);
            CollectionDefinition collection = CollectionDefinition.fromRequest(request);
            assertEquals(consistency, CollectionDefinition.fromJson(collection.toJson()).getConsistency());
        }
    }

    /**
     * Creates the synthetic collection request.
     *
     * @param name the logical resource name or configuration key
     * @param primaryType the primary-key data type
     * @param isAutoId whether the primary key is generated by the database
     * @return the official synthetic collection request
     */
    public static CreateCollectionReq request(String name, DataType primaryType, boolean isAutoId) {
        CreateCollectionReq.CollectionSchema schema =
                CreateCollectionReq.CollectionSchema.builder().enableDynamicField(false).build();
        schema.addField(
                AddFieldReq.builder()
                        .fieldName("custom_key")
                        .dataType(primaryType)
                        .isPrimaryKey(true)
                        .autoID(isAutoId)
                        .maxLength(128)
                        .build());
        schema.addField(
                AddFieldReq.builder()
                        .fieldName("embedding")
                        .dataType(DataType.FloatVector)
                        .dimension(2)
                        .build());
        schema.addField(
                AddFieldReq.builder()
                        .fieldName("title")
                        .dataType(DataType.VarChar)
                        .maxLength(128)
                        .build());
        return CreateCollectionReq.builder().collectionName(name).collectionSchema(schema).build();
    }

    @Test
    public void quickCreateUsesCustomNamesAndExplicitlyDisablesDynamicFields() {
        CollectionDefinition collection =
                CollectionDefinition.fromRequest(
                        CreateCollectionReq.builder()
                                .collectionName("quick_schema")
                                .dimension(3)
                                .enableDynamicField(false)
                                .primaryFieldName("custom_id")
                                .vectorFieldName("embedding")
                                .build());
        assertEquals("custom_id", collection.primary().getName());
        assertEquals(3, collection.field("embedding").getDimension());
    }

    @Test
    public void optionalFieldsUseVersionedTypedMetadataAndKeepLegacyDefinitions() {
        CreateCollectionReq request = request("defaults", DataType.Int64, false);
        request.getCollectionSchema()
                .addField(
                        AddFieldReq.builder()
                                .fieldName("large")
                                .dataType(DataType.Int64)
                                .defaultValue(9007199254740993L)
                                .build());
        CollectionDefinition definition = CollectionDefinition.fromRequest(request);
        CollectionDefinition restored = CollectionDefinition.fromJson(definition.toJson());
        assertEquals(9007199254740993L, restored.field("large").getDefaultValue().get());
        request.getCollectionSchema().getFieldSchemaList().get(3).setDefaultValue(4L);
        assertEquals(9007199254740993L, restored.field("large").toPublicField().getDefaultValue());
        FieldDefinition copied = restored.withName("defaults_copy").field("large");
        copied.toPublicField().setDefaultValue(5L);
        assertEquals(
                9007199254740993L,
                org.opengauss.milvus.vector.EntityCodec.encode(copied, com.google.gson.JsonNull.INSTANCE)
                        .get());
        assertEquals(
                9007199254740995L,
                org.opengauss.milvus.vector.EntityCodec.encode(
                                copied, new com.google.gson.JsonPrimitive(9007199254740995L))
                        .get());
        assertEquals(9007199254740993L,
                CollectionDefinition.fromJson(definition.toJson()).field("large").getDefaultValue().get());
        CollectionDefinition legacy =
                CollectionDefinition.fromRequest(request("legacy", DataType.Int64, false));
        assertEquals(
                legacy.getCollectionId(),
                CollectionDefinition.fromJson(legacy.toJson()).getCollectionId());
    }

    @Test
    public void dynamicSchemaPersistsAndQuickCreatePreservesItsFlag() {
        CreateCollectionReq request = request("dynamic", DataType.Int64, false);
        request.getCollectionSchema().setEnableDynamicField(true);
        CollectionDefinition value = CollectionDefinition.fromRequest(request);
        org.junit.Assert.assertTrue(
                CollectionDefinition.fromJson(value.toJson())
                        .toPublicSchema()
                        .isEnableDynamicField());
        org.junit.Assert.assertTrue(
                CollectionDefinition.fromRequest(
                                CreateCollectionReq.builder()
                                        .collectionName("quick_dynamic")
                                        .dimension(2)
                                        .enableDynamicField(true)
                                        .build())
                        .toPublicSchema()
                        .isEnableDynamicField());
    }

    @Test
    public void rejectsUnknownStoredFormatAndUnsupportedFieldFlags() {
        try {
            CollectionDefinition.fromJson("{\"format\":99}");
            fail("future metadata format must not be silently adopted");
        } catch (OpenGaussMilvusException expected) {
            assertEquals("not_started", expected.getCommitOutcome());
            assertEquals("Unsupported collection storage layout", expected.getMessage());
        }
        CreateCollectionReq request = request("items", DataType.Int64, false);
        request.getCollectionSchema().getFieldSchemaList().get(2).setEnableAnalyzer(true);
        try {
            CollectionDefinition.fromRequest(request);
            fail("unsupported analyzer option must not be lost");
        } catch (OpenGaussMilvusException expected) {
            assertEquals("not_started", expected.getCommitOutcome());
        }
    }
}
