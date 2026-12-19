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

import io.milvus.common.utils.JsonUtils;
import io.milvus.v2.common.DataType;

import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.FieldDefinition;

import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.List;

/**
 * Strict official JSON values to bound JDBC values, preserving integer precision.
 *
 * @since 0.1.0
 */
public final class EntityCodec {
    private EntityCodec() {}

    /**
     * Validates and converts one declared field without constructing SQL from user values.
     *
     * @param field the declared field metadata
     * @param value the value to validate or convert
     * @return the validated JDBC scalar value or vector literal
     */
    public static java.util.Optional<Object> encode(FieldDefinition field, JsonElement value) {
        JsonElement effective = value;
        if (value == null || value.isJsonNull()) {
            java.util.Optional<Object> fallback = field.getDefaultValue();
            if (!fallback.isPresent()) {
                Checks.require(field.isNullable(), "A required field has no value or default");
                return java.util.Optional.empty();
            }
            effective = JsonUtils.toJsonTree(fallback.get());
        }
        long maximum = signedIntegerMaximum(field.getType());
        if (maximum != 0) {
            requireIntegerRange(effective, maximum);
        }
        return java.util.Optional.of(encodeValue(field, effective));
    }

    private static Object encodeValue(FieldDefinition field, JsonElement value) {
        if (field.isVector()) {
            return VectorCodec.encode(field, value);
        }
        if (field.getType() == DataType.JSON) {
            return Checks.json(value);
        }
        if (field.getType() == DataType.Array) {
            return normalizeArray(field, value).toString();
        }
        Object converted;
        try {
            converted = field.convertValue(value);
        } catch (IllegalArgumentException
                | IllegalStateException
                | ClassCastException
                | UnsupportedOperationException
                | NullPointerException
                | io.milvus.v2.exception.MilvusClientException
                | io.milvus.exception.ParamException failure) {
            Checks.require(false, "Value cannot be converted to its declared scalar type");
            throw new IllegalStateException("Invalid scalar");
        }
        switch (field.getType()) {
            case Int8:
                return (long) Number.class.cast(converted).byteValue();
            case Int16:
                return (long) Number.class.cast(converted).shortValue();
            case Int32:
                return (long) Number.class.cast(converted).intValue();
            case Int64:
                return Number.class.cast(converted).longValue();
            case Float:
            case Double:
                Checks.require(
                        Double.isFinite(Number.class.cast(converted).doubleValue()),
                        "Floating values must be finite");
                break;
            case VarChar:
                requireUtf8Length(String.class.cast(converted), field.getMaxLength());
                break;
            default:
                break;
        }
        return converted;
    }

    private static void requireUtf8Length(String value, int maxLength) {
        Checks.require(
                value.getBytes(StandardCharsets.UTF_8).length <= maxLength,
                "VarChar exceeds maxLength bytes");
    }

    private static long signedIntegerMaximum(DataType type) {
        switch (type) {
            case Int8:
                return Byte.MAX_VALUE;
            case Int16:
                return Short.MAX_VALUE;
            case Int32:
                return Integer.MAX_VALUE;
            case Int64:
                return Long.MAX_VALUE;
            default:
                return 0;
        }
    }

    private static void requireIntegerRange(JsonElement value, long maximum) {
        Checks.require(value.isJsonPrimitive(), "Integer fields require numeric values");
        try {
            BigDecimal number = value.getAsBigDecimal();
            Checks.require(
                    number.compareTo(BigDecimal.valueOf(-maximum - 1)) >= 0
                            && number.compareTo(BigDecimal.valueOf(maximum)) <= 0,
                    "Integer value is outside its field range");
        } catch (NumberFormatException failure) {
            Checks.require(false, "Integer fields require numeric values");
        }
    }

    static JsonArray normalizeArray(FieldDefinition field, JsonElement value) {
        Checks.require(value.isJsonArray(), "Array fields require a JSON array");
        JsonArray input = value.getAsJsonArray();
        Checks.require(input.size() <= field.getMaxCapacity(), "Array capacity exceeded");
        DataType elementType = field.getElementType();
        long maximum = signedIntegerMaximum(elementType);
        if (maximum != 0) {
            for (JsonElement item : input) {
                requireIntegerRange(item, maximum);
            }
        }
        List<?> converted;
        try {
            converted = List.class.cast(field.convertValue(value));
        } catch (IllegalArgumentException
                | IllegalStateException
                | ClassCastException
                | io.milvus.exception.ParamException failure) {
            Checks.require(false, "Array elements cannot be converted to their declared type");
            throw new IllegalStateException("Invalid array");
        }
        return encodeArray(field, elementType, converted);
    }

    private static JsonArray encodeArray(FieldDefinition field, DataType elementType, List<?> converted) {
        int maxLength = field.getMaxLength();
        JsonArray encoded = new JsonArray();
        for (Object scalar : converted) {
            Checks.require(
                    !(scalar instanceof Number)
                            || Double.isFinite(Number.class.cast(scalar).doubleValue()),
                    "Array components must be finite");
            Checks.require(scalar != null, "Array elements cannot be null");
            switch (elementType) {
                case VarChar:
                    String text = String.class.cast(scalar);
                    // The official array conversion does not run the scalar UTF-16 length check.
                    Checks.require(
                            text.length() <= maxLength,
                            "Value cannot be converted to its declared scalar type");
                    requireUtf8Length(text, maxLength);
                    encoded.add(text);
                    break;
                case Bool:
                    encoded.add(Boolean.class.cast(scalar));
                    break;
                case Int8:
                    encoded.add(Number.class.cast(scalar).byteValue());
                    break;
                case Int16:
                    encoded.add(Number.class.cast(scalar).shortValue());
                    break;
                default:
                    encoded.add(Number.class.cast(scalar));
                    break;
            }
        }
        return encoded;
    }

    /**
     * Encodes a finite FloatVector with its declared dimension.
     *
     * @param value the value to validate or convert
     * @param dimension the expected vector dimension
     * @return the finite vector encoded as a database vector literal
     */
    public static String vector(JsonElement value, int dimension) {
        Checks.require(
                value != null && value.isJsonArray() && value.getAsJsonArray().size() == dimension,
                "FloatVector dimension mismatch");
        JsonArray result = new JsonArray();
        for (JsonElement item : value.getAsJsonArray()) {
            Checks.require(
                    item != null && item.isJsonPrimitive(), "Vector components require numbers");
            try {
                // Match the SQL baseline: parse binary64 before narrowing to wire binary32.
                float number = (float) item.getAsDouble();
                Checks.require(Float.isFinite(number), "Vector components must be finite");
                result.add(number);
            } catch (NumberFormatException failure) {
                Checks.require(false, "Vector components require numeric values");
            }
        }
        return result.toString();
    }

    /**
     * Reads official response values without passing integer keys through a double.
     *
     * @param field the declared field metadata
     * @param rows the JDBC query result set
     * @param column the one-based result column
     * @return the decoded result described above
     * @throws SQLException if the underlying operation cannot complete
     */
    public static java.util.Optional<Object> decode(
            FieldDefinition field, ResultSet rows, int column) throws SQLException {
        if (rows.getObject(column) == null) {
            return java.util.Optional.empty();
        }
        return java.util.Optional.of(decodeValue(field, rows, column));
    }

    private static Object decodeValue(FieldDefinition field, ResultSet rows, int column)
            throws SQLException {
        switch (field.getType()) {
            case Int8:
            case Int16:
            case Int32:
                return rows.getInt(column);
            case Int64:
                return rows.getLong(column);
            case Bool:
                return rows.getBoolean(column);
            case Float:
                return rows.getFloat(column);
            case Double:
                return rows.getDouble(column);
            case VarChar:
                return rows.getString(column);
            case JSON:
                return com.google.gson.JsonParser.parseString(rows.getString(column));
            case Array:
                return decodeArray(field, rows.getString(column));
            case SparseFloatVector:
                return SparseCodec.decode(field, rows.getString(column));
            case BinaryVector:
            case Float16Vector:
            case BFloat16Vector:
                return VectorCodec.decode(field, rows.getString(column));
            case FloatVector:
                JsonArray values = JsonUtils.fromJson(rows.getString(column), JsonArray.class);
                List<Float> vector = new ArrayList<>();
                for (JsonElement value : values) {
                    vector.add(value.getAsFloat());
                }
                return vector;
            default:
                throw new SQLException("Unsupported stored field", "XX000");
        }
    }

    private static List<Object> decodeArray(FieldDefinition field, String value) {
        JsonArray array = com.google.gson.JsonParser.parseString(value).getAsJsonArray();
        List<Object> decoded = new ArrayList<>();
        FieldDefinition element = element(field);
        for (JsonElement item : array) {
            Object converted = encode(element, item).get();
            if (field.getElementType() == io.milvus.v2.common.DataType.Int8
                    || field.getElementType() == io.milvus.v2.common.DataType.Int16
                    || field.getElementType() == io.milvus.v2.common.DataType.Int32) {
                decoded.add(Number.class.cast(converted).intValue());
            } else {
                decoded.add(converted);
            }
        }
        return decoded;
    }

    private static FieldDefinition element(FieldDefinition field) {
        return FieldDefinition.from(
                io.milvus.v2.service.collection.request.CreateCollectionReq.FieldSchema.builder()
                        .name("element")
                        .dataType(field.getElementType())
                        .maxLength(field.getMaxLength())
                        .build(),
                100);
    }
}
