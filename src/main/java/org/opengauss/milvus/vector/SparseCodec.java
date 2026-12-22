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

import com.google.gson.JsonElement;
import com.google.gson.JsonParser;

import io.milvus.common.utils.JsonUtils;

import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.FieldDefinition;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.SortedMap;
import java.util.TreeMap;

/** Preserves sparse zero entries separately from the finite-capacity exact SQL vector. */
final class SparseCodec {
    static final int MAX_COORDINATES = 32768;
    static final long MAX_PROJECTED_BYTES = MAX_COORDINATES * 64L;

    private SparseCodec() {}

    static SortedMap<Long, Float> decode(FieldDefinition field, String text) {
        Checks.require(text.length() <= MAX_PROJECTED_BYTES, "Sparse JSON exceeds the projection budget");
        return values(field, JsonParser.parseString(text));
    }

    static String json(FieldDefinition field, JsonElement value) {
        return json(values(field, value));
    }

    static void encodeColumns(FieldDefinition field, JsonElement value, List<Object> columns) {
        if (field.isNullable() && (value == null || value.isJsonNull())) {
            columns.add(null);
            columns.add(null);
            return;
        }
        Checks.require(value != null && !value.isJsonNull(), "A required field has no value or default");
        SortedMap<Long, Float> parsed = values(field, value);
        columns.add(json(parsed));
        columns.add(sql(field, parsed));
    }

    private static String json(SortedMap<Long, Float> values) {
        return JsonUtils.toJson(values);
    }

    private static String sql(FieldDefinition field, SortedMap<Long, Float> parsed) {
        List<String> entries = new ArrayList<>();
        for (Map.Entry<Long, Float> entry : parsed.entrySet()) {
            if (entry.getValue() != 0F) {
                entries.add((entry.getKey() + 1L) + ":" + entry.getValue());
            }
        }
        Checks.require(entries.size() <= 16000, "Sparse fields allow at most 16000 nonzero entries");
        return "{" + String.join(",", entries) + "}/" + field.sparseCapacity();
    }

    static String query(FieldDefinition field, Object value) {
        Checks.require(value instanceof SortedMap, "Sparse query requires a SortedMap<Long,Float>");
        SortedMap<?, ?> map = SortedMap.class.cast(value);
        Checks.require(map.size() <= MAX_COORDINATES, "Too many sparse coordinates");

        SortedMap<Long, Float> canonical = new TreeMap<>();
        for (Map.Entry<?, ?> entry : map.entrySet()) {
            Checks.require(
                    entry.getKey() instanceof Long && entry.getValue() instanceof Float,
                    "Sparse query keys and values require Long and Float");
            Float weight = Float.class.cast(entry.getValue());
            Checks.require(Float.isFinite(weight), "Sparse query values must be finite");
            canonical.put(Long.class.cast(entry.getKey()), weight);
        }
        for (long key : canonical.keySet()) {
            Checks.require(
                    key >= 0 && key < field.sparseCapacity(),
                    "Sparse coordinate or value exceeds supported capacity");
        }
        return sql(field, canonical);
    }

    private static SortedMap<Long, Float> values(FieldDefinition field, JsonElement value) {
        Checks.require(value != null && value.isJsonObject(), "Expected a sparse object");
        Checks.require(value.getAsJsonObject().size() <= MAX_COORDINATES, "Too many sparse coordinates");
        int nonzero = 0;
        SortedMap<Long, Float> result = new TreeMap<>();
        for (Map.Entry<String, JsonElement> entry : value.getAsJsonObject().entrySet()) {
            Checks.require(entry.getKey().matches("0|[1-9][0-9]{0,8}"), "Invalid sparse coordinate");
            long key = Long.parseLong(entry.getKey());
            Checks.require(key < field.sparseCapacity() && entry.getValue().isJsonPrimitive()
                    && entry.getValue().getAsJsonPrimitive().isNumber(), "Invalid sparse coordinate or value");
            float number = entry.getValue().getAsFloat();
            Checks.require(Float.isFinite(number), "Sparse weight must be finite");
            if (number != 0F) {
                nonzero++;
            }
            Checks.require(nonzero <= 16000, "Sparse fields allow at most 16000 nonzero entries");
            result.put(key, number);
        }
        return result;
    }
}
