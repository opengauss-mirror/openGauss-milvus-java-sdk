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

import com.google.gson.stream.JsonReader;
import com.google.gson.stream.JsonToken;

import io.milvus.v2.exception.ErrorCode;

import org.opengauss.milvus.OpenGaussMilvusException;

import java.io.IOException;
import java.io.StringReader;
import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.Locale;
import java.util.Set;

/**
 * Validation shared by public request boundaries.
 *
 * @since 0.1.0
 */
public final class Checks {
    /**
     * Checks catalog objects before Gson can merge duplicate member names.
     *
     * @param json the collection or index directory value
     */
    public static void catalogKeys(String json) {
        try (JsonReader reader = new JsonReader(new StringReader(json))) {
            readCatalogKeys(reader, 0);
            require(reader.peek() == JsonToken.END_DOCUMENT, "Trailing catalog content");
        } catch (IOException | IllegalStateException failure) {
            require(false, "Invalid catalog JSON");
        }
    }

    private static void readCatalogKeys(JsonReader reader, int depth) throws IOException {
        require(depth <= 2, "Invalid catalog nesting");
        Set<String> keys = new HashSet<>();
        reader.beginObject();
        while (reader.hasNext()) {
            require(keys.add(reader.nextName()), "Duplicate catalog key");
            if (reader.peek() == JsonToken.BEGIN_OBJECT) {
                readCatalogKeys(reader, depth + 1);
            } else {
                require(reader.peek() != JsonToken.BEGIN_ARRAY, "Unexpected catalog array");
                reader.skipValue();
            }
        }
        reader.endObject();
    }

    /**
     * Maximum serialized UTF-8 size of one JSON field.
     */
    public static final int MAX_JSON_BYTES = 65536;

    /**
     * Maximum UTF-8 byte length of a newly created Milvus field name.
     */
    public static final int MAX_FIELD_NAME_BYTES = 63;

    private static final String ASCII_NAME_PATTERN = "[A-Za-z_][A-Za-z0-9_]{0,254}";

    private static final Set<String> FILTER_RESERVED_FIELD_NAMES = Collections.unmodifiableSet(
            new HashSet<>(Arrays.asList(
                    "and", "or", "not", "in", "like", "is", "null", "none", "true", "false", "exists")));

    private Checks() {}

    /**
     * Rejects an unsupported request before executing SQL.
     *
     * @param isSupported whether the requested capability is supported
     * @param reason the credential-free rejection description
     */
    public static void require(boolean isSupported, String reason) {
        if (!isSupported) {
            throw new OpenGaussMilvusException(
                    ErrorCode.INVALID_PARAMS, reason, null, "not_started");
        }
    }

    /**
     * Parses a public numeric option without passing through a floating-point approximation.
     *
     * @param value a number or its decimal string form
     * @param reason the diagnostic for an invalid number
     * @return the exact decimal value
     */
    public static BigDecimal decimal(Object value, String reason) {
        require(value instanceof Number || value instanceof String, reason);
        try {
            return new BigDecimal(value.toString());
        } catch (NumberFormatException failure) {
            require(false, reason);
            throw new IllegalStateException(failure);
        }
    }

    /**
     * Rejects non-integral or unrepresentable options before range validation.
     *
     * @param value the exact decimal option
     * @param reason the diagnostic for an invalid integer
     * @return the exact integer value
     */
    public static int exactInteger(BigDecimal value, String reason) {
        try {
            return value.intValueExact();
        } catch (ArithmeticException failure) {
            require(false, reason);
            throw new IllegalStateException(failure);
        }
    }

    /**
     * Validates JSON numbers before binding to structured storage.
     *
     * @param value the structured field value
     * @return JSON text with projection-safe finite numbers
     */
    public static String json(com.google.gson.JsonElement value) {
        new JsonValueBudget().include(value);
        String result = value == null ? "null" : value.toString();
        require(result.getBytes(java.nio.charset.StandardCharsets.UTF_8).length <= MAX_JSON_BYTES,
                "JSON exceeds 65536 bytes");
        return result;
    }

    /**
     * Restricts operations to the current default logical namespace.
     *
     * @param databaseName the logical database name
     */
    public static void database(String databaseName) {
        if (databaseName != null && !databaseName.isEmpty()) {
            name(databaseName);
        }
    }

    /**
     * Validates a Milvus logical name, which is stored as a bound value rather than an SQL identifier.
     *
     * @param value the value to validate or convert
     */
    public static void name(String value) {
        require(
                value != null && value.matches(ASCII_NAME_PATTERN),
                "Names must use ASCII letters, digits or underscores and start with a letter or"
                        + " underscore");
    }

    /**
     * Checks whether a field name satisfies the unified Unicode identifier contract for new fields.
     *
     * @param value the candidate field name
     * @return true when the name is valid for CreateCollection and AddCollectionField
     */
    public static boolean isValidFieldName(String value) {
        if (value == null || value.isEmpty() || value.indexOf('\0') >= 0) {
            return false;
        }
        int utf8Bytes = value.getBytes(StandardCharsets.UTF_8).length;
        if (utf8Bytes < 1 || utf8Bytes > MAX_FIELD_NAME_BYTES) {
            return false;
        }
        if (FILTER_RESERVED_FIELD_NAMES.contains(value.toLowerCase(Locale.ROOT))) {
            return false;
        }
        int firstCodePoint = value.codePointAt(0);
        if (!Character.isLetter(firstCodePoint)) {
            return false;
        }
        for (int index = Character.charCount(firstCodePoint); index < value.length(); ) {
            int codePoint = value.codePointAt(index);
            if (!Character.isLetter(codePoint)
                    && !Character.isDigit(codePoint)
                    && codePoint != '_') {
                return false;
            }
            index += Character.charCount(codePoint);
        }
        return true;
    }

    /**
     * Validates a newly declared field name on collection creation or field addition.
     *
     * @param value the candidate field name
     */
    public static void fieldName(String value) {
        require(
                isValidFieldName(value),
                "Field names must be 1..63 UTF-8 bytes, start with a Unicode letter, continue with"
                        + " Unicode letters, digits or underscores, and avoid filter reserved words");
    }

    /**
     * Validates a field name reference on read, query, index, or schema maintenance paths,
     * keeping both Unicode fields and pre-existing legacy ASCII fields accessible.
     *
     * @param value the field name reference
     */
    public static void fieldReference(String value) {
        boolean isLegacyAscii = value != null
                && !value.startsWith("_og_")
                && value.matches(ASCII_NAME_PATTERN);
        require(
                isValidFieldName(value) || isLegacyAscii,
                "Invalid field name reference");
    }
}
