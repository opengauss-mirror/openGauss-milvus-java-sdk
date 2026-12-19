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

package org.opengauss.milvus.vector;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

import com.google.gson.JsonParser;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.CreateCollectionReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.FieldDefinition;

/**
 * Structured values retain typed array elements and exact JSON numbers.
 *
 * @since 0.1.0
 */
public class StructuredCodecTest {
    @Test
    public void jsonIntegersOutsideTheOfficialLongProjectionRangeAreRejected() {
        java.util.List<String> invalid =
                java.util.Arrays.asList("9223372036854775808", "-9223372036854775809",
                        "1e19", "-1e19", "9.223372036854775808e18", "{\"nested\":[1e19]}");
        for (String value : invalid) {
            assertThrows(
                    OpenGaussMilvusException.class,
                    () -> org.opengauss.milvus.schema.Checks.json(JsonParser.parseString(value)));
        }
        assertEquals(
                "9223372036854775807",
                org.opengauss.milvus.schema.Checks.json(
                        JsonParser.parseString("9223372036854775807")));
        for (String valid : java.util.Arrays.asList("9.223372036854775807e18",
                "-9.223372036854775808e18", "1.00000000000000000001e19", "0.123400")) {
            assertEquals(valid, org.opengauss.milvus.schema.Checks.json(JsonParser.parseString(valid)));
        }
    }

    @Test
    public void jsonSizeValidationRetainsInputAndRejectsCycles() {
        com.google.gson.JsonObject value = new com.google.gson.JsonObject();
        value.add("nested", JsonParser.parseString("[true,null,9007199254740993]"));
        String original = value.toString();
        com.google.gson.JsonObject decoded = JsonParser.parseString(
                org.opengauss.milvus.schema.Checks.json(value)).getAsJsonObject();
        assertEquals(original, decoded.toString());
        assertEquals(9007199254740993L, decoded.getAsJsonArray("nested").get(2).getAsLong());
        value.addProperty("text", String.join("", java.util.Collections.nCopies(65536, "x")));
        String oversized = value.toString();
        assertThrows(OpenGaussMilvusException.class,
                () -> org.opengauss.milvus.schema.Checks.json(value));
        assertEquals(oversized, value.toString());
        value.remove("text");
        value.add("self", value);
        assertThrows(OpenGaussMilvusException.class,
                () -> org.opengauss.milvus.schema.Checks.json(value));
    }

    @Test
    public void jsonNullEncodingRetainsThePriorUtilityContract() {
        assertEquals("null", org.opengauss.milvus.schema.Checks.json(null));
    }

    @Test
    public void jsonObjectNullMembersAreRetainedLikeOfficialSerialization() {
        com.google.gson.JsonElement value =
                JsonParser.parseString("{\"nil\":null,\"nested\":{\"n\":null}}");
        assertEquals(value.toString(), org.opengauss.milvus.schema.Checks.json(value));
    }

    @Test
    public void declaredJsonPreservesNestedTypesAndLargeIntegers() {
        FieldDefinition field =
                FieldDefinition.from(
                        CreateCollectionReq.FieldSchema.builder()
                                .name("payload")
                                .dataType(DataType.JSON)
                                .isNullable(true)
                                .build(),
                        103);
        String value = "{\"large\":9007199254740993,\"nested\":[true,null,\"中文\"]}";
        assertEquals(
                JsonParser.parseString(value),
                JsonParser.parseString(
                        String.class.cast(
                                EntityCodec.encode(field, JsonParser.parseString(value))
                                        .orElse(null))));
        com.google.gson.JsonObject decoded = JsonParser.parseString(String.class.cast(
                EntityCodec.encode(field, JsonParser.parseString(value)).orElse(null))).getAsJsonObject();
        assertEquals(9007199254740993L, decoded.get("large").getAsLong());
        assertEquals(null, EntityCodec.encode(field, null).orElse(null));
    }

    @Test
    public void arraysValidateCapacityElementsAndUtf8BeforeBinding() {
        FieldDefinition numbers = array(DataType.Int64, 2);
        assertEquals(
                "[9007199254740993,2]",
                EntityCodec.encode(numbers, JsonParser.parseString("[9007199254740993,2]"))
                        .orElse(null));
        assertThrows(
                OpenGaussMilvusException.class,
                () -> EntityCodec.encode(numbers, JsonParser.parseString("[1,2,3]")).orElse(null));
        assertThrows(
                OpenGaussMilvusException.class,
                () -> EntityCodec.encode(numbers, JsonParser.parseString("[1,null]")).orElse(null));
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        EntityCodec.encode(
                                        array(DataType.VarChar, 2),
                                        JsonParser.parseString("[\"中文\"]"))
                                .orElse(null));
    }

    @Test
    public void integerArrayElementsAreCheckedBeforeOfficialNarrowing() {
        DataType[] types = {DataType.Int8, DataType.Int16, DataType.Int32, DataType.Int64};
        String[] boundaries = {
            "[-128,127]", "[-32768,32767]", "[-2147483648,2147483647]",
            "[-9223372036854775808,9223372036854775807]"
        };
        String[] overflows = {
            "[7,128]", "[7,-32769]", "[7,2147483648]", "[7,9.223372036854775808e18]"
        };
        for (int index = 0; index < types.length; index++) {
            FieldDefinition field = array(types[index], 2);
            assertEquals(boundaries[index],
                    EntityCodec.encode(field, JsonParser.parseString(boundaries[index])).get());
            com.google.gson.JsonElement overflow = JsonParser.parseString(overflows[index]);
            OpenGaussMilvusException failure =
                    assertThrows(OpenGaussMilvusException.class, () -> EntityCodec.encode(field, overflow));
            assertEquals("not_started", failure.getCommitOutcome());
        }
    }

    @Test
    public void officialIntegerArrayConversionAndNestedNonFiniteJson() {
        assertEquals(
                "[1]",
                EntityCodec.encode(array(DataType.Int64, 2), JsonParser.parseString("[1.5]"))
                        .get());
        FieldDefinition json =
                FieldDefinition.from(
                        CreateCollectionReq.FieldSchema.builder()
                                .name("payload")
                                .dataType(DataType.JSON)
                                .build(),
                        103);
        com.google.gson.JsonObject value = new com.google.gson.JsonObject();
        value.addProperty("bad", Double.NaN);
        assertThrows(OpenGaussMilvusException.class, () -> EntityCodec.encode(json, value));
    }

    @Test
    public void jsonDefaultsAreRejectedLikeTheNativeBaseline() {
        com.google.gson.JsonObject fallback = new com.google.gson.JsonObject();
        fallback.addProperty("count", 9007199254740993L);
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        FieldDefinition.from(
                                CreateCollectionReq.FieldSchema.builder()
                                        .name("payload")
                                        .dataType(DataType.JSON)
                                        .defaultValue(fallback)
                                        .build(),
                                103));
    }

    @Test
    public void floatArrayOverflowRemainsAnAdapterParameterError() {
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        EntityCodec.encode(
                                array(DataType.Float, 2), JsonParser.parseString("[1e39]")));
    }

    private FieldDefinition array(DataType type, int capacity) {
        return FieldDefinition.from(
                CreateCollectionReq.FieldSchema.builder()
                        .name("values")
                        .dataType(DataType.Array)
                        .elementType(type)
                        .maxCapacity(capacity)
                        .maxLength(3)
                        .build(),
                104);
    }
}
