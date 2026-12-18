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
    private SparseCodec() {}

    static SortedMap<Long, Float> decode(FieldDefinition field, String text) {
        return values(field, JsonParser.parseString(text));
    }

    static String json(FieldDefinition field, JsonElement value) {
        return json(values(field, value));
    }

    static void encodeColumns(FieldDefinition field, JsonElement value, List<Object> columns) {
        Checks.require(value != null && !value.isJsonNull(), "A required field has no value or default");
        SortedMap<Long, Float> parsed = values(field, value);
        columns.add(json(parsed));
        columns.add(sql(parsed));
    }

    private static String json(SortedMap<Long, Float> values) {
        return JsonUtils.toJson(values);
    }

    private static String sql(SortedMap<Long, Float> parsed) {
        List<String> entries = new ArrayList<>();
        for (Map.Entry<Long, Float> entry : parsed.entrySet()) {
            if (entry.getValue() != 0F) {
                entries.add((entry.getKey() + 1L) + ":" + entry.getValue());
            }
        }
        return "{" + String.join(",", entries) + "}/1000000000";
    }

    static String query(Object value) {
        Checks.require(value instanceof SortedMap, "Sparse query requires a SortedMap<Long,Float>");
        SortedMap<?, ?> map = SortedMap.class.cast(value);
        Checks.require(map.size() <= 16000, "Sparse query allows at most 16000 entries");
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
                    key >= 0 && key < 1000000000L,
                    "Sparse coordinate or value exceeds supported capacity");
        }
        return sql(canonical);
    }

    private static SortedMap<Long, Float> values(FieldDefinition field, JsonElement value) {
        Checks.require(
                value != null && value.isJsonObject() && value.getAsJsonObject().size() <= 16000,
                "Sparse fields allow at most 16000 entries");
        Object official;
        try {
            official = field.convertValue(value);
        } catch (io.milvus.exception.ParamException
                | IllegalArgumentException
                | NullPointerException
                | com.google.gson.JsonParseException failure) {
            Checks.require(false, "Invalid sparse values");
            throw new IllegalStateException("Invalid sparse");
        }
        Checks.require(
                official instanceof SortedMap, "Official sparse conversion requires a sorted map");
        SortedMap<Long, Float> result = new TreeMap<>();
        Map<?, ?> converted = Map.class.cast(official);
        for (Map.Entry<?, ?> entry : converted.entrySet()) {
            Checks.require(
                    entry.getKey() instanceof Long && entry.getValue() instanceof Float,
                    "Invalid sparse key or value");
            long key = Long.class.cast(entry.getKey());
            float number = Float.class.cast(entry.getValue());
            Checks.require(
                    key >= 0 && key < 1000000000L && Float.isFinite(number),
                    "Sparse coordinate or value exceeds supported capacity");
            result.put(key, number);
        }
        return result;
    }
}
