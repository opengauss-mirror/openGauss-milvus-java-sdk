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

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;

import io.milvus.common.utils.Float16Utils;
import io.milvus.common.utils.JsonUtils;
import io.milvus.v2.common.DataType;
import io.milvus.v2.service.vector.request.data.BFloat16Vec;
import io.milvus.v2.service.vector.request.data.BaseVector;
import io.milvus.v2.service.vector.request.data.Float16Vec;
import io.milvus.v2.service.vector.request.data.FloatVec;

import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.FieldDefinition;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;

/**
 *
 * Dense vector wire conversion using the pinned official half-precision utilities.
 *
 * @since 0.1.0
 */
public final class VectorCodec {
    private VectorCodec() {}

    /**
     *
     * Encodes official insert byte arrays or ordinary FloatVector components.
     *
     * @param field validated field definition
     * @param value official JSON field value
     * @return bound numeric SQL vector literal
     */
    public static String encode(FieldDefinition field, JsonElement value) {
        if (field.getType() == DataType.SparseFloatVector) {
            return SparseCodec.json(field, value);
        }
        if (field.getType() == DataType.BinaryVector) {
            return BinaryCodec.encode(field, value);
        }
        if (field.getType() == DataType.FloatVector) {
            return EntityCodec.vector(value, field.getDimension());
        }
        Checks.require(
                value != null && value.isJsonArray(), "Low-precision vectors require byte arrays");
        Checks.require(
                value.getAsJsonArray().size() == field.getDimension() * 2,
                "Low-precision vector byte dimension mismatch");
        ByteBuffer bytes;
        try {
            Object converted = field.convertValue(value);
            Checks.require(
                    converted instanceof ByteBuffer, "Low-precision data must decode to bytes");
            bytes = ByteBuffer.class.cast(converted);
        } catch (io.milvus.exception.ParamException | IllegalArgumentException failure) {
            Checks.require(false, "Invalid low-precision vector bytes");
            throw new IllegalStateException("Invalid vector");
        }
        return encodeHalfPrecision(field.getType(), bytes);
    }

    private static List<Float> readHalf(ByteBuffer bytes) {
        List<Float> result = new java.util.ArrayList<>();
        java.nio.Buffer.class.cast(bytes).rewind();
        while (bytes.hasRemaining()) {
            result.add(fromHalf(bytes.getShort()));
        }
        return result;
    }

    private static ByteBuffer writeHalf(List<Float> components) {
        ByteBuffer bytes = ByteBuffer.allocate(components.size() * 2).order(ByteOrder.LITTLE_ENDIAN);
        for (float value : components) {
            bytes.putShort(toHalf(value));
        }
        return bytes;
    }

    static float fromHalf(short bits) {
        int exponent = (bits >>> 10) & 31;
        Checks.require(exponent != 31, "Vector components must be finite");
        int fraction = bits & 1023;
        float value = exponent == 0 ? Math.scalb((float) fraction, -24)
                : Math.scalb((float) (1024 + fraction), exponent - 25);
        return bits < 0 ? -value : value;
    }

    static short toHalf(float value) {
        Checks.require(Float.isFinite(value) && Math.abs(value) < 65520F, "FP16 component is out of range");
        int sign = (Float.floatToRawIntBits(value) >>> 16) & 32768;
        int exponent = Math.max(-14, Math.getExponent(value));
        // Scaling by a power of two is exact. Rounding can carry into the next exponent.
        int significand = (int) Math.rint(Math.scalb(Math.abs((double) value), 10 - exponent));
        return (short) (sign | (((exponent + 14) << 10) + significand));
    }

    private static String encodeHalfPrecision(DataType type, ByteBuffer bytes) {
        ByteBuffer buffer = bytes.asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN);
        List<Float> components =
                type == DataType.Float16Vector
                        ? readHalf(buffer)
                        : Float16Utils.bf16BufferToVector(buffer);
        JsonArray result = new JsonArray();
        for (Float component : components) {
            Checks.require(Float.isFinite(component), "Vector components must be finite");
            result.add(component);
        }
        return result.toString();
    }

    /**
     *
     * Converts a matching official query without changing the caller's buffer position.
     *
     * @param field validated vector field
     * @param vector official query object
     * @return bound SQL literal
     */
    public static String query(FieldDefinition field, BaseVector vector) {
        if (field.getType() == DataType.SparseFloatVector) {
            Checks.require(
                    vector instanceof io.milvus.v2.service.vector.request.data.SparseFloatVec,
                    "Sparse fields require SparseFloatVec queries");
            return SparseCodec.query(field, vector.getData());
        }
        if (field.getType() == DataType.BinaryVector) {
            Checks.require(
                    vector instanceof io.milvus.v2.service.vector.request.data.BinaryVec,
                    "Binary fields require BinaryVec queries");
            Checks.require(vector.getData() instanceof ByteBuffer, "Binary query requires bytes");
            ByteBuffer data = ByteBuffer.class.cast(vector.getData());
            Checks.require(
                    data.limit() == field.getDimension() / 8, "Binary query dimension mismatch");
            return BinaryCodec.query(data);
        }
        if (vector instanceof FloatVec) {
            return floatQuery(field, vector.getData());
        }
        boolean isMatching =
                field.getType() == DataType.Float16Vector
                        ? vector instanceof Float16Vec
                        : field.getType() == DataType.BFloat16Vector
                                && vector instanceof BFloat16Vec;
        Checks.require(isMatching, "Query vector type must match its declared field");
        Checks.require(
                vector.getData() instanceof ByteBuffer,
                "Low precision queries require a byte buffer");
        ByteBuffer data = ByteBuffer.class.cast(vector.getData());
        Checks.require(
                data.limit() == 2 * field.getDimension(), "Low precision query dimension mismatch");
        return encodeHalfPrecision(field.getType(), data);
    }

    private static String floatQuery(FieldDefinition field, Object data) {
        Checks.require(data instanceof java.util.List, "FloatVec requires a numeric list");
        java.util.List<?> values = java.util.List.class.cast(data);
        Checks.require(values.size() == field.getDimension(), "Query vector dimension mismatch");
        JsonArray converted = new JsonArray();
        for (Object item : values) {
            Checks.require(item instanceof Number, "Vector components require numbers");
            float value = Number.class.cast(item).floatValue();
            Checks.require(Float.isFinite(value), "Vector components must be finite");
            float quantized;
            if (field.getType() == DataType.Float16Vector) {
                quantized = fromHalf(toHalf(value));
            } else if (field.getType() == DataType.BFloat16Vector) {
                // Native 3.0.2 FloatVec-to-BF16 search truncates the low 16 bits.
                quantized =
                        Float16Utils.bf16ToFloat((short) (Float.floatToRawIntBits(value) >>> 16));
            } else {
                quantized = value;
            }
            Checks.require(Float.isFinite(quantized), "Quantized vector components must be finite");
            converted.add(quantized);
        }
        return converted.toString();
    }

    /**
     *
     * Copies the official buffer's bytes from zero through limit, preserving its state.
     *
     * @param buffer caller-owned vector buffer
     * @return independent JSON byte array
     */
    public static JsonArray bytes(ByteBuffer buffer) {
        ByteBuffer copy = buffer.duplicate();
        byte[] data = new byte[copy.limit()];
        java.nio.Buffer.class.cast(copy).rewind();
        copy.get(data);
        return JsonUtils.toJsonTree(data).getAsJsonArray();
    }

    /**
     *
     * Restores the public ByteBuffer response for a finite quantized SQL vector.
     *
     * @param field validated low-precision field
     * @param text database vector literal
     * @return independent little-endian public byte buffer
     */
    public static ByteBuffer decode(FieldDefinition field, String text) {
        if (field.getType() == DataType.BinaryVector) {
            return BinaryCodec.decode(text);
        }
        JsonArray values = com.google.gson.JsonParser.parseString(text).getAsJsonArray();
        java.util.List<Float> components = new java.util.ArrayList<>();
        for (JsonElement item : values) {
            components.add(item.getAsFloat());
        }
        ByteBuffer encoded =
                field.getType() == DataType.Float16Vector
                        ? writeHalf(components)
                        : Float16Utils.f32VectorToBf16Buffer(components);
        java.nio.Buffer.class.cast(encoded).rewind();
        return encoded;
    }
}
