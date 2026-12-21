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

import com.google.gson.stream.JsonReader;
import com.google.gson.stream.JsonToken;

import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.Checks;

import java.io.IOException;
import java.io.StringReader;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Parses the official JSON parameter string without duplicate keys or arbitrary SQL forwarding.
 *
 * @since 0.1.0
 */
final class RouteParameters {
    private RouteParameters() {}

    static Map<String, Object> parse(String source) {
        Map<String, Object> values = new LinkedHashMap<>();
        if (source == null || source.isEmpty()) {
            return values;
        }
        Checks.require(
                source.getBytes(StandardCharsets.UTF_8).length <= 65536,
                "Hybrid route parameters exceed 65536 bytes");
        try (JsonReader reader = new JsonReader(new StringReader(source))) {
            reader.setLenient(false);
            read(reader, values, false);
            Checks.require(
                    reader.peek() == JsonToken.END_DOCUMENT, "Trailing hybrid route parameters");
        } catch (IOException | IllegalStateException failure) {
            throw new OpenGaussMilvusException(
                    io.milvus.v2.exception.ErrorCode.INVALID_PARAMS,
                    "Invalid hybrid route parameter JSON",
                    null,
                    "not_started");
        }
        return values;
    }

    private static void read(JsonReader reader, Map<String, Object> values, boolean isNested)
            throws IOException {
        reader.beginObject();
        boolean hasNested = false;
        while (reader.hasNext()) {
            String key = reader.nextName();
            if (key.equals("params")) {
                Checks.require(!isNested && !hasNested, "Duplicate or nested params wrapper");
                hasNested = true;
                read(reader, values, true);
            } else {
                Checks.require(
                        (key.equals("metric_type") || SearchOptions.isRangeOrTuning(key))
                                && !values.containsKey(key),
                        "Unknown or duplicate hybrid route parameter");
                JsonToken token = reader.peek();
                Checks.require(
                        token == JsonToken.STRING || token == JsonToken.NUMBER,
                        "Hybrid route parameter requires a number or string");
                Checks.require(
                        !key.equals("metric_type") || token == JsonToken.STRING,
                        "Hybrid metric requires a string");
                values.put(key, reader.nextString());
            }
        }
        reader.endObject();
    }
}
