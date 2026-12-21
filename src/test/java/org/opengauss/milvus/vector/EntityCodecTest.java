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
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import com.google.gson.JsonElement;
import com.google.gson.JsonParser;
import com.google.gson.JsonPrimitive;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.vector.request.data.BFloat16Vec;
import io.milvus.v2.service.vector.request.data.BinaryVec;
import io.milvus.v2.service.vector.request.data.Float16Vec;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.FieldDefinition;

import java.nio.Buffer;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Scalar precision, vector dimensions and byte-length validation.
 *
 * @since 0.1.0
 */
public class EntityCodecTest {
    @Test
    public void int64RetainsPrecisionBeyondDouble() {
        FieldDefinition field = field(DataType.Int64, 0, 0);
        assertEquals(
                Long.valueOf(9007199254740993L),
                EntityCodec.encode(field, new JsonPrimitive(9007199254740993L)).orElse(null));
        assertEquals(
                Long.valueOf(12), EntityCodec.encode(field, new JsonPrimitive("12")).orElse(null));
        assertEquals(
                Long.valueOf(3), EntityCodec.encode(field, new JsonPrimitive(3.9)).orElse(null));
        assertEquals(
                Boolean.TRUE,
                EntityCodec.encode(field(DataType.Bool, 0, 0), new JsonPrimitive("TRUE"))
                        .orElse(null));
    }

    @Test
    public void integerRangeIsCheckedBeforeOfficialNarrowing() {
        DataType[] types = {DataType.Int8, DataType.Int16, DataType.Int32, DataType.Int64};
        long[] minima = {Byte.MIN_VALUE, Short.MIN_VALUE, Integer.MIN_VALUE, Long.MIN_VALUE};
        long[] maxima = {Byte.MAX_VALUE, Short.MAX_VALUE, Integer.MAX_VALUE, Long.MAX_VALUE};
        for (int index = 0; index < types.length; index++) {
            FieldDefinition integer = field(types[index], 0, 0);
            java.math.BigDecimal low = java.math.BigDecimal.valueOf(minima[index]);
            java.math.BigDecimal high = java.math.BigDecimal.valueOf(maxima[index]);
            assertEquals(minima[index], EntityCodec.encode(integer, new JsonPrimitive(low)).get());
            assertEquals(maxima[index], EntityCodec.encode(integer, new JsonPrimitive(high)).get());
            rejects(integer, new JsonPrimitive(low.subtract(java.math.BigDecimal.ONE)));
            rejects(integer, new JsonPrimitive(high.add(java.math.BigDecimal.ONE)));
            rejects(integer, new JsonPrimitive(high.add(new java.math.BigDecimal("0.1"))));
            rejects(integer, new JsonPrimitive(high.add(java.math.BigDecimal.ONE).toPlainString()));
            assertEquals(-3L, EntityCodec.encode(integer, new JsonPrimitive(-3.9)).get());
        }
    }

    @Test
    public void vectorsAndUtf8LimitsAreCheckedBeforeSql() {
        rejects(field(DataType.VarChar, 0, 3), new JsonPrimitive("中文"));
        rejects(field(DataType.FloatVector, 2, 0), JsonParser.parseString("[1]"));
        rejects(field(DataType.Float, 0, 0), new JsonPrimitive(Double.NaN));
        assertEquals(
                "[1.0,2.0]",
                EntityCodec.encode(
                                field(DataType.FloatVector, 2, 0), JsonParser.parseString("[1,2]"))
                        .orElse(null));
    }

    @Test
    public void floatVectorMidpointsRoundThroughDoubleBeforeFloat() {
        assertEquals(
                "[1.0,-1.0]",
                EntityCodec.encode(field(DataType.FloatVector, 2, 0),
                        JsonParser.parseString("[1.0000000596046448,-1.0000000596046448]"))
                        .orElse(null));
        rejects(field(DataType.FloatVector, 2, 0), JsonParser.parseString("[1e400,0]"));
        rejects(field(DataType.FloatVector, 2, 0), JsonParser.parseString("[1e39,0]"));
        rejects(field(DataType.FloatVector, 2, 0), JsonParser.parseString("[\"invalid\",0]"));
    }

    @Test
    public void officialParameterErrorsRemainAdapterErrors() {
        OpenGaussMilvusException rejected =
                org.junit.Assert.assertThrows(
                        OpenGaussMilvusException.class,
                        () ->
                                EntityCodec.encode(
                                                field(DataType.Int64, 0, 0),
                                                JsonParser.parseString("{\"unexpected\":1}"))
                                        .orElse(null));
        assertEquals("not_started", rejected.getCommitOutcome());
        org.junit.Assert.assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        EntityCodec.encode(field(DataType.Bool, 0, 0), JsonParser.parseString("[]"))
                                .orElse(null));
    }

    @Test
    public void lowPrecisionBytesRequireExactDimensionsAndFiniteValues() {
        DataType[] types = {DataType.Float16Vector, DataType.BFloat16Vector};
        for (DataType type : types) {
            FieldDefinition vector = field(type, 2, 0);
            assertEquals(
                    "[1.0,2.0]",
                    EntityCodec.encode(
                                    vector,
                                    JsonParser.parseString(
                                            type == DataType.Float16Vector
                                                    ? "[0,60,0,64]"
                                                    : "[-128,63,0,64]"))
                            .get());
            rejects(vector, JsonParser.parseString("[0,60,0]"));
            rejects(
                    vector,
                    JsonParser.parseString(
                            type == DataType.Float16Vector
                                    ? "[0,124,0,124]"
                                    : "[-128,127,-128,127]"));
        }
    }

    @Test
    public void lowPrecisionFloatQueriesFollowNativeConversion() {
        FieldDefinition half = field(DataType.Float16Vector, 2, 0);
        assertEquals(
                "[1.0996094,2.1992188]",
                VectorCodec.query(
                        half,
                        new io.milvus.v2.service.vector.request.data.FloatVec(
                                java.util.Arrays.asList(1.1F, 2.2F))));
        assertEquals(
                "[1.09375,2.1875]",
                VectorCodec.query(
                        field(DataType.BFloat16Vector, 2, 0),
                        new io.milvus.v2.service.vector.request.data.FloatVec(
                                java.util.Arrays.asList(1.1F, 2.2F))));
    }

    @Test
    public void byteQueryUsesLittleEndianLimitAndPreservesCallerState() {
        FieldDefinition vector = field(DataType.Float16Vector, 2, 0);
        ByteBuffer buffer = slicedQueryBytes(new byte[] {99, 0, 60, 0, 64, 99});
        assertEquals(
                "[1.0,2.0]",
                VectorCodec.query(vector, new Float16Vec(buffer)));
        assertEquals(2, buffer.position());
        assertEquals(4, buffer.limit());
        assertEquals(ByteOrder.BIG_ENDIAN, buffer.order());
        Buffer.class.cast(buffer).reset();
        assertEquals(1, buffer.position());
        Buffer.class.cast(buffer).limit(3);
        org.junit.Assert.assertThrows(
                OpenGaussMilvusException.class,
                () -> VectorCodec.query(vector, new Float16Vec(buffer)));
    }

    @Test
    public void bfloatByteQueryReadsSlicedBufferAndRejectsNonFiniteValues() {
        FieldDefinition vector = field(DataType.BFloat16Vector, 2, 0);
        ByteBuffer buffer = slicedQueryBytes(new byte[] {99, -128, 63, 0, 64, 99});
        assertEquals("[1.0,2.0]", VectorCodec.query(vector, new BFloat16Vec(buffer)));
        ByteBuffer infinity = slicedQueryBytes(new byte[] {99, -128, 127, 0, 64, 99});
        org.junit.Assert.assertThrows(
                OpenGaussMilvusException.class,
                () -> VectorCodec.query(vector, new BFloat16Vec(infinity)));
    }

    @Test
    public void binaryBytesRetainLeadingZeroesAndHighBits() {
        FieldDefinition binary = field(DataType.BinaryVector, 16, 0);
        assertEquals(
                "0000000010000001",
                EntityCodec.encode(binary, JsonParser.parseString("[0,-127]")).get());
        rejects(binary, JsonParser.parseString("[0]"));
    }

    @Test
    public void binaryQueryReadsSlicedBytesInBitOrder() {
        FieldDefinition binary = field(DataType.BinaryVector, 16, 0);
        ByteBuffer buffer = slicedQueryBytes(new byte[] {99, 0, -127, 99});
        assertEquals("X0081", VectorCodec.query(binary, new BinaryVec(buffer)));
        assertEquals(2, buffer.position());
        assertEquals(2, buffer.limit());
        Buffer.class.cast(buffer).reset();
        assertEquals(1, buffer.position());
    }

    private static ByteBuffer slicedQueryBytes(byte[] values) {
        ByteBuffer original = ByteBuffer.wrap(values, 1, values.length - 2);
        ByteBuffer slice = original.slice().asReadOnlyBuffer().order(ByteOrder.BIG_ENDIAN);
        Buffer.class.cast(slice).position(1).mark().position(2);
        return slice;
    }

    @Test
    public void sparseQueryCountsExplicitZerosBeforeCopying() {
        FieldDefinition sparse = field(DataType.SparseFloatVector, 0, 0);
        java.util.SortedMap<Long, Float> query = new java.util.TreeMap<>();
        for (long key = 0; key < SparseCodec.MAX_COORDINATES; key++) {
            query.put(key, 0F);
        }
        assertEquals("{}/1000000000", SparseCodec.query(sparse, query));
        query.put((long) SparseCodec.MAX_COORDINATES, 0F);
        org.junit.Assert.assertThrows(OpenGaussMilvusException.class, () -> SparseCodec.query(sparse, query));
    }

    @Test
    public void sparseCoordinatesAreZeroBasedAndSqlCapacityIsExplicit() {
        FieldDefinition sparse = field(DataType.SparseFloatVector, 0, 0);
        assertEquals(
                "{\"0\":1.0,\"2\":2.0}",
                EntityCodec.encode(sparse, JsonParser.parseString("{\"0\":1,\"2\":2}")).get());
        java.util.List<Object> columns = new java.util.ArrayList<>();
        SparseCodec.encodeColumns(sparse, JsonParser.parseString("{\"0\":1,\"2\":2}"), columns);
        assertEquals(java.util.Arrays.asList("{\"0\":1.0,\"2\":2.0}",
                "{1:1.0,3:2.0}/1000000000"), columns);
        rejects(sparse, JsonParser.parseString("{\"1000000000\":1}"));
        assertEquals("{}", EntityCodec.encode(sparse, JsonParser.parseString("{}")).get());
    }

    @Test
    public void signedSparseWeightsRoundTripAndKeepExplicitZeroInTheLogicalMap() {
        FieldDefinition sparse = field(DataType.SparseFloatVector, 0, 0);
        JsonElement input = JsonParser.parseString("{\"0\":-1,\"5\":0}");
        Object stored = EntityCodec.encode(sparse, input).get();
        assertTrue(stored instanceof String);
        java.util.SortedMap<Long, Float> decoded = SparseCodec.decode(sparse, String.class.cast(stored));
        assertEquals(Float.valueOf(-1F), decoded.get(0L));
        assertEquals(Float.valueOf(0F), decoded.get(5L));
        assertEquals(
                "{1:-1.0}/1000000000",
                VectorCodec.query(
                        sparse,
                        new io.milvus.v2.service.vector.request.data.SparseFloatVec(decoded)));
    }

    @Test
    public void sparseMalformedKeysAndQueryValuesKeepParameterErrors() {
        FieldDefinition sparse = field(DataType.SparseFloatVector, 0, 0);
        rejects(sparse, JsonParser.parseString("{\"1.5\":1}"));
        rejects(sparse, JsonParser.parseString("{\"01\":1,\"1\":2}"));
        rejects(sparse, JsonParser.parseString("{\"0\":null}"));
        java.util.SortedMap<Long, Float> values = new java.util.TreeMap<>();
        values.put(0L, Float.NaN);
        org.junit.Assert.assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        VectorCodec.query(
                                sparse,
                                new io.milvus.v2.service.vector.request.data.SparseFloatVec(
                                        values)));
    }

    @Test
    public void emptySparseQueryFollowsNativeEmptyResults() {
        FieldDefinition sparse = field(DataType.SparseFloatVector, 0, 0);
        assertEquals(
                "{}/1000000000",
                VectorCodec.query(
                        sparse,
                        new io.milvus.v2.service.vector.request.data.SparseFloatVec(
                                new java.util.TreeMap<Long, Float>())));
    }

    private FieldDefinition field(DataType type, int dimension, int length) {
        return FieldDefinition.from(
                CreateCollectionReq.FieldSchema.builder()
                        .name("value")
                        .dataType(type)
                        .dimension(dimension)
                        .maxLength(length)
                        .build(),
                100);
    }

    private void rejects(FieldDefinition field, com.google.gson.JsonElement value) {
        try {
            EntityCodec.encode(field, value).orElse(null);
            fail("unsupported value must be rejected");
        } catch (OpenGaussMilvusException expected) {
            assertEquals("not_started", expected.getCommitOutcome());
        }
    }
}
