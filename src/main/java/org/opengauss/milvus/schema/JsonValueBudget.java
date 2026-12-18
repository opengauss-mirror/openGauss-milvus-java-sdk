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

import com.google.gson.JsonElement;
import com.google.gson.JsonPrimitive;
import java.math.BigDecimal;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.Set;

/** Validates JSON numbers for storage and official projection. */
final class JsonValueBudget {
    private final Set<JsonElement> ancestors =
            Collections.newSetFromMap(new IdentityHashMap<JsonElement, Boolean>());

    void include(JsonElement value) {
        if (value == null || value.isJsonNull()) {
            return;
        }
        if (value.isJsonPrimitive()) {
            JsonPrimitive primitive = value.getAsJsonPrimitive();
            if (primitive.isNumber()) {
                number(primitive);
            }
            return;
        }
        Checks.require(ancestors.add(value), "JSON values cannot contain cycles");
        try {
            if (value.isJsonArray()) {
                for (JsonElement item : value.getAsJsonArray()) {
                    include(item);
                }
            } else {
                for (java.util.Map.Entry<String, JsonElement> entry : value.getAsJsonObject().entrySet()) {
                    include(entry.getValue());
                }
            }
        } finally {
            ancestors.remove(value);
        }
    }

    private void number(JsonPrimitive value) {
        Checks.require(Double.isFinite(value.getAsDouble()), "JSON numbers must be finite");
        BigDecimal decimal;
        try {
            decimal = value.getAsBigDecimal();
        } catch (NumberFormatException unsupported) {
            Checks.require(false, "JSON number exceeds the supported precision or scale");
            throw new IllegalStateException("Invalid JSON number");
        }
        // JSONB expands exponent notation before the official integer projection.
        if (decimal.scale() <= 0) {
            Checks.require(
                    decimal.compareTo(BigDecimal.valueOf(Long.MIN_VALUE)) >= 0
                            && decimal.compareTo(BigDecimal.valueOf(Long.MAX_VALUE)) <= 0,
                    "JSON integers must fit the official signed 64-bit projection");
        }
    }
}
