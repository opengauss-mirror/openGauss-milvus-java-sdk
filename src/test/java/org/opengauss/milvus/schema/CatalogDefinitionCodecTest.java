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
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import com.google.gson.Gson;
import com.google.gson.JsonObject;

import io.milvus.grpc.CollectionSchema;
import io.milvus.grpc.FieldSchema;
import io.milvus.grpc.FunctionSchema;
import io.milvus.grpc.KeyValuePair;
import io.milvus.grpc.ValueField;
import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.CreateCollectionReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;

import java.util.Arrays;
import java.util.Base64;
import java.util.Collections;

/**
 * Regression fixtures for independently versioned logical and SQL metadata.
 *
 * @since 0.1.0
 */
public class CatalogDefinitionCodecTest {
    private static final Gson JSON = new Gson();
    private static final long LARGE_DEFAULT = 9007199254740993L;

    @Test
    public void collectionDescriptionAtEncodedLimitRoundTripsButNextByteIsRejected() {
        CreateCollectionReq request = SchemaTest.request("schema_limit", DataType.Int64, false);
        String initial = CollectionDefinition.fromRequest(request).toJson();
        int schemaBytes = Base64.getDecoder().decode(object(initial).get("logicalSchema").getAsString()).length;
        // A nonempty description adds one tag byte and four length bytes at this boundary.
        int descriptionBytes = 3_145_728 - schemaBytes - 5;
        request.setDescription(description(descriptionBytes));
        String stored = CollectionDefinition.fromRequest(request).toJson();
        assertEquals(4_194_304, object(stored).get("logicalSchema").getAsString().length());
        assertEquals(request.getDescription(), CollectionDefinition.fromJson(stored).getDescription());

        request.setDescription(description(descriptionBytes + 1));
        OpenGaussMilvusException failed = assertThrows(OpenGaussMilvusException.class,
                () -> CollectionDefinition.fromRequest(request).toJson());
        assertEquals("Collection schema is too large", failed.getMessage());
    }

    @Test
    public void oversizedAddedFieldCannotEncodeAndOriginalCollectionRemainsReadable() {
        CollectionDefinition original = CollectionDefinition.fromRequest(
                SchemaTest.request("field_limit", DataType.Int64, false));
        String stored = original.toJson();
        CreateCollectionReq.FieldSchema extra = CreateCollectionReq.FieldSchema.builder()
                .name("extra").dataType(DataType.Int64).isNullable(true)
                .description(description(3_145_729)).build();
        OpenGaussMilvusException failed = assertThrows(OpenGaussMilvusException.class,
                () -> original.withAddedField(extra).toJson());
        assertEquals("Collection schema is too large", failed.getMessage());
        assertEquals(stored, original.toJson());
        CollectionDefinition restored = CollectionDefinition.fromJson(original.toJson());
        assertEquals("field_limit", restored.getName());
        assertEquals(1, restored.getSchemaRevision());
        assertEquals(3, restored.fields().size());
        assertEquals(original.primary().getFieldId(), restored.primary().getFieldId());
        assertEquals(stored, restored.toJson());
    }

    private static String description(int length) {
        char[] text = new char[length];
        Arrays.fill(text, 'a');
        return new String(text);
    }

    @Test
    public void readsOfficialEnvelopeKeepingLargeDefaultAndFieldIdentity() {
        CollectionSchema logical = scalarSchema(LARGE_DEFAULT);
        CollectionDefinition decoded = CollectionDefinition.fromJson(envelope(logical, false));
        assertEquals(LARGE_DEFAULT, decoded.field("large").getDefaultValue().get());
        assertEquals(105, decoded.field("large").getFieldId());
        assertEquals("f105", decoded.field("large").column());
        assertEquals(Arrays.asList("id", "v", "large"), Arrays.asList(
                decoded.fields().get(0).getName(), decoded.fields().get(1).getName(),
                decoded.fields().get(2).getName()));
        assertEquals(2, decoded.getSchemaRevision());
        assertTrue(decoded.hasPartitionStorage());
        assertFalse(decoded.hasMultipleVectors());

        CollectionDefinition added = decoded.withAddedField(
                CreateCollectionReq.FieldSchema.builder().name("later")
                        .dataType(DataType.Int64).isNullable(true).build());
        assertEquals(106, added.field("later").getFieldId());
        JsonObject stored = object(added.toJson());
        assertEquals(1, stored.get("format").getAsInt());
        assertFalse(stored.has("encodingVersion"));
        assertEquals(107, stored.getAsJsonObject("sql").get("nextFieldId").getAsInt());
        CollectionDefinition reread = CollectionDefinition.fromJson(added.toJson());
        assertEquals(LARGE_DEFAULT, reread.field("large").toPublicField().getDefaultValue());
    }

    @Test
    public void officialInt64DefaultsKeepTheirOneofAndAllLongBits() {
        for (long value : new long[] {LARGE_DEFAULT, Long.MIN_VALUE, Long.MAX_VALUE, 0, -1}) {
            CollectionDefinition decoded = CollectionDefinition.fromJson(envelope(scalarSchema(value), false));
            assertEquals(Long.valueOf(value), decoded.field("large").getDefaultValue().get());
            assertEquals(Long.valueOf(value), CollectionDefinition.fromJson(decoded.toJson())
                    .field("large").toPublicField().getDefaultValue());
        }
        CollectionSchema wrongOneof = scalarSchema(1).toBuilder()
                .setFields(2, scalarSchema(1).getFields(2).toBuilder()
                        .setDefaultValue(ValueField.newBuilder().setStringData("1"))).build();
        assertThrows(OpenGaussMilvusException.class,
                () -> CollectionDefinition.fromJson(envelope(wrongOneof, false)));
    }

    @Test
    public void newCollectionsNormalizeMissingDescriptions() {
        for (String description : new String[] {null, ""}) {
            CreateCollectionReq request = SchemaTest.request("presence", DataType.Int64, false);
            request.setDescription(description);
            request.getCollectionSchema().getField("title").setDescription(description);
            CollectionDefinition original = CollectionDefinition.fromRequest(request);
            assertEquals(1, object(original.toJson()).get("format").getAsInt());
            CollectionDefinition restored = CollectionDefinition.fromJson(original.toJson()).withName("renamed");
            assertEquals(description == null ? "" : description, restored.getDescription());
            assertEquals(description == null ? "" : description,
                    restored.field("title").toPublicField().getDescription());
            assertNull(restored.field("title").toPublicField().getDefaultValue());
            assertFalse(restored.field("title").getDefaultValue().isPresent());
        }
    }

    @Test
    public void sparseLogicalSchemaRejectsDenseDimensions() {
        CollectionSchema sparse = CollectionSchema.newBuilder().setName("sparse_schema")
                .addFields(primary())
                .addFields(FieldSchema.newBuilder().setName("v").setFieldID(101)
                        .setDataType(io.milvus.grpc.DataType.SparseFloatVector)).build();
        CollectionDefinition decoded = CollectionDefinition.fromJson(envelope(sparse, false));
        assertEquals(0, decoded.field("v").getDimension());
        assertNull(decoded.field("v").toPublicField().getDimension());
        CollectionSchema explicitZero = sparse.toBuilder().setFields(1,
                sparse.getFields(1).toBuilder().addTypeParams(parameter("dim", "0"))).build();
        assertEquals(0, CollectionDefinition.fromJson(envelope(explicitZero, false)).field("v").getDimension());
        CollectionSchema denseDimension = sparse.toBuilder().setFields(1,
                sparse.getFields(1).toBuilder().addTypeParams(parameter("dim", "128"))).build();
        assertThrows(OpenGaussMilvusException.class,
                () -> CollectionDefinition.fromJson(envelope(denseDimension, false)));
    }

    @Test
    public void officialFunctionIdentityAndGeneratedOutputSurviveRoundTrip() {
        CollectionSchema logical = CollectionSchema.newBuilder().setName("bm25_schema")
                .addFields(primary())
                .addFields(FieldSchema.newBuilder().setName("text").setFieldID(101)
                        .setDataType(io.milvus.grpc.DataType.VarChar)
                        .addTypeParams(parameter("max_length", "128"))
                        .addTypeParams(parameter("enable_analyzer", "true")))
                .addFields(FieldSchema.newBuilder().setName("sparse").setFieldID(105)
                        .setDataType(io.milvus.grpc.DataType.SparseFloatVector)
                        .setIsFunctionOutput(true))
                .addFunctions(FunctionSchema.newBuilder().setName("text_bm25").setId(1000)
                        .setDescription(description(65536))
                        .setType(io.milvus.grpc.FunctionType.BM25)
                        .addInputFieldNames("text").addInputFieldIds(101)
                        .addOutputFieldNames("sparse").addOutputFieldIds(105)).build();
        CollectionDefinition decoded = CollectionDefinition.fromJson(envelope(logical, true));
        CollectionDefinition restored = CollectionDefinition.fromJson(decoded.toJson());
        CreateCollectionReq.Function function = restored.toPublicSchema().getFunctionList().get(0);
        assertEquals(Long.valueOf(1000), (Object) function.getId());
        assertEquals(65536, function.getDescription().length());
        assertEquals(Collections.singletonList(101L), function.getInputFieldIds());
        assertEquals(Collections.singletonList(105L), function.getOutputFieldIds());
        assertTrue(restored.field("sparse").isFunctionOutput());
        assertEquals(Boolean.TRUE, restored.field("sparse").toPublicField().getIsFunctionOutput());
        assertEquals(2, restored.storageFields().size());

        CollectionSchema wrongReference = logical.toBuilder().setFunctions(0,
                logical.getFunctions(0).toBuilder().setOutputFieldIds(0, 101)).build();
        assertThrows(OpenGaussMilvusException.class,
                () -> CollectionDefinition.fromJson(envelope(wrongReference, true)));
        CollectionSchema missingOutputFlag = logical.toBuilder().setFields(2,
                logical.getFields(2).toBuilder().setIsFunctionOutput(false)).build();
        assertThrows(OpenGaussMilvusException.class,
                () -> CollectionDefinition.fromJson(envelope(missingOutputFlag, true)));
    }

    @Test
    public void supportedScalarDefaultsRetainTheirDeclaredTypes() {
        java.util.List<DataType> types = java.util.Arrays.asList(DataType.Bool, DataType.Int8, DataType
                .Int16, DataType.Int32,
                DataType.Int64, DataType.Float, DataType.Double, DataType.VarChar);
        java.util.List<Object> defaults = java.util.Arrays.asList(false, (short) -128, Short
                .MIN_VALUE, Integer.MIN_VALUE,
                Long.MIN_VALUE, 1.25F, 1.25D, "");
        for (int index = 0; index < types.size(); index++) {
            CreateCollectionReq request = SchemaTest.request("default_type", DataType.Int64, false);
            request.getCollectionSchema().getFieldSchemaList().add(CreateCollectionReq.FieldSchema.builder()
                    .name("optional").dataType(types.get(index)).maxLength(16).isNullable(true)
                    .defaultValue(defaults.get(index)).build());
            CollectionDefinition parsed = CollectionDefinition.fromRequest(request);
            FieldDefinition restored = CollectionDefinition.fromJson(parsed.toJson()).field("optional");
            assertEquals(defaults.get(index), restored.getDefaultValue().get());
            assertEquals(defaults.get(index), restored.toPublicField().getDefaultValue());
        }
    }

    @Test
    public void newEncodingRejectsMalformedOrUnsupportedLogicalState() {
        JsonObject valid = object(envelope(scalarSchema(1), false));
        JsonObject unknownVersion = valid.deepCopy();
        unknownVersion.addProperty("encodingVersion", 2);
        assertUnsupportedLayout(unknownVersion.toString());
        JsonObject fractionalVersion = valid.deepCopy();
        fractionalVersion.addProperty("encodingVersion", 1.5);
        assertUnsupportedLayout(fractionalVersion.toString());
        JsonObject malformed = valid.deepCopy();
        malformed.addProperty("logicalSchema", "%%%");
        assertUnsupportedLayout(malformed.toString());
    }

    @Test
    public void rejectsLegacyFormatsMissingMetadataAndLegacyLayoutFlags() {
        JsonObject valid = object(envelope(scalarSchema(1), true));
        for (int legacyFormat = 2; legacyFormat <= 10; legacyFormat++) {
            JsonObject old = valid.deepCopy();
            old.addProperty("format", legacyFormat);
            assertUnsupportedLayout(old.toString());
        }
        JsonObject missingFormat = valid.deepCopy();
        missingFormat.remove("format");
        assertUnsupportedLayout(missingFormat.toString());

        JsonObject noMarker = valid.deepCopy();
        noMarker.getAsJsonObject("sql").addProperty("hasStorageMarker", false);
        assertUnsupportedLayout(noMarker.toString());

        JsonObject missingMarker = valid.deepCopy();
        missingMarker.getAsJsonObject("sql").remove("partitions");
        assertUnsupportedLayout(missingMarker.toString());

        JsonObject noVisibility = valid.deepCopy();
        noVisibility.getAsJsonObject("sql").addProperty("hasVisibility", false);
        assertUnsupportedLayout(noVisibility.toString());

        JsonObject missingVisibility = valid.deepCopy();
        missingVisibility.getAsJsonObject("sql").remove("sparseCapacity");
        assertUnsupportedLayout(missingVisibility.toString());

        JsonObject legacyLayout = valid.deepCopy();
        legacyLayout.getAsJsonObject("sql").addProperty("layoutVersion", 4);
        assertUnsupportedLayout(legacyLayout.toString());

        JsonObject missingSql = valid.deepCopy();
        missingSql.remove("sql");
        assertUnsupportedLayout(missingSql.toString());
    }

    private static void assertUnsupportedLayout(String json) {
        OpenGaussMilvusException error = assertThrows(
                OpenGaussMilvusException.class, () -> CollectionDefinition.fromJson(json));
        assertEquals("Unsupported collection storage layout", error.getMessage());
    }

    @Test
    public void publicSchemaKeepsUnsupportedDefaultsAndCreatesCollection() {
        CollectionDefinition source = CollectionDefinition.fromRequest(
                SchemaTest.request("schema_source", DataType.Int64, false));
        CreateCollectionReq.CollectionSchema exposed = source.toPublicSchema();
        assertNull(exposed.getExternalSpec());
        CollectionDefinition copied = CollectionDefinition.fromRequest(CreateCollectionReq.builder()
                .collectionName("schema_copy").collectionSchema(exposed).build());
        assertEquals(source.fields().size(), copied.fields().size());
        assertEquals(source.primary().getType(), copied.primary().getType());
    }

    @Test
    public void standardAnalyzerUsesOnlyEnableFlag() {
        CreateCollectionReq.FieldSchema field = CreateCollectionReq.FieldSchema.builder()
                .name("text").dataType(DataType.VarChar).maxLength(128).enableAnalyzer(true)
                .analyzerParams(Collections.singletonMap("type", "standard")).build();
        FieldDefinition text = FieldDefinition.from(field, 101);
        org.junit.Assert.assertTrue(text.isAnalyzerEnabled());
        org.junit.Assert.assertFalse(text.logical().getTypeParamsList().stream()
                .anyMatch(pair -> pair.getKey().equals("analyzer_params")));
    }

    @Test
    public void sharedCatalogRejectsDuplicateMembers() {
        String data = CollectionDefinition.fromRequest(SchemaTest.request("items", DataType.Int64, false)).toJson();
        for (String invalid : new String[] {
            data.replace("\"_default\":", "\"_default\":true,\"_default\":"),
            data.replace("\"format\":", "\"format\":1,\"format\":"),
            data.replace("\"schemaRevision\":", "\"schemaRevision\":1,\"schemaRevision\":")
        }) {
            assertThrows(OpenGaussMilvusException.class, () -> CollectionDefinition.fromJson(invalid));
        }
        assertThrows(OpenGaussMilvusException.class,
                () -> Checks.catalogKeys("{\"sql\":{\"sparseCapacity\":{\"104\":8,\"104\":32}}}"));
        assertThrows(OpenGaussMilvusException.class,
                () -> Checks.catalogKeys("{\"101\":{\"params\":{\"M\":16,\"M\":48}}}"));
    }

    @Test
    public void publicAnalyzerRejectsUnsupportedType() {
        CreateCollectionReq.FieldSchema field = CreateCollectionReq.FieldSchema.builder()
                .name("text").dataType(DataType.VarChar).maxLength(128).enableAnalyzer(true)
                .analyzerParams(Collections.singletonMap("type", "unknown")).build();
        assertThrows(OpenGaussMilvusException.class, () -> FieldDefinition.from(field, 101));
    }

    @Test
    public void rejectUnsupportedStoredRoutingAndUnknownDefaultSemantics() {
        CollectionSchema.Builder logical = scalarSchema(9L).toBuilder();
        FieldSchema.Builder field = logical.getFieldsBuilder(2);
        field.setIsPartitionKey(true);
        assertThrows(OpenGaussMilvusException.class,
                () -> CollectionDefinition.fromJson(envelope(logical.build(), true)));
        field.clearIsPartitionKey();
        field.getDefaultValueBuilder().setUnknownFields(com.google.protobuf.UnknownFieldSet.newBuilder()
                .mergeVarintField(2000, 1).build());
        assertThrows(OpenGaussMilvusException.class,
                () -> CollectionDefinition.fromJson(envelope(logical.build(), true)));
    }

    private static CollectionSchema scalarSchema(long defaultValue) {
        return CollectionSchema.newBuilder().setName("j3_persist")
                .addFields(primary())
                .addFields(FieldSchema.newBuilder().setName("v").setFieldID(101)
                        .setDataType(io.milvus.grpc.DataType.FloatVector)
                        .addTypeParams(parameter("dim", "2")))
                .addFields(FieldSchema.newBuilder().setName("large").setFieldID(105)
                        .setDataType(io.milvus.grpc.DataType.Int64)
                        .setDefaultValue(ValueField.newBuilder().setLongData(defaultValue))).build();
    }

    private static FieldSchema.Builder primary() {
        return FieldSchema.newBuilder().setName("id").setFieldID(100).setIsPrimaryKey(true)
                .setDataType(io.milvus.grpc.DataType.Int64);
    }

    private static KeyValuePair parameter(String name, String value) {
        return KeyValuePair.newBuilder().setKey(name).setValue(value).build();
    }

    /**
     * Builds a shared v1 persisted catalog JSON envelope for schema decoding tests.
     *
     * @param logical the protobuf collection schema
     * @param hasPartitions whether to include partition storage metadata
     * @return the serialized catalog definition JSON
     */
    public static String envelope(CollectionSchema logical, boolean hasPartitions) {
        JsonObject value = new JsonObject();
        value.addProperty("format", 1);
        value.addProperty("logicalSchema", Base64.getEncoder().encodeToString(logical.toByteArray()));
        JsonObject sql = object("{\"collectionId\":\"1\",\"consistencyLevel\":2,"
                + "\"nextFieldId\":106,\"schemaRevision\":2}");
        sql.add("partitions", object("{\"_default\":false}"));
        JsonObject capacities = new JsonObject();
        logical.getFieldsList().stream().filter(field -> !field.getIsFunctionOutput()
                && field.getDataType() == io.milvus.grpc.DataType.SparseFloatVector)
                .forEach(field -> capacities.addProperty(Long.toString(field.getFieldID()), 1000000000));
        sql.add("sparseCapacity", capacities);
        value.add("sql", sql);
        return value.toString();
    }

    private static JsonObject object(String value) {
        return JSON.fromJson(value, JsonObject.class);
    }
}
