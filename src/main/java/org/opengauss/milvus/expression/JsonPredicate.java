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

package org.opengauss.milvus.expression;

import io.milvus.v2.common.DataType;

import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.FieldDefinition;

import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Function;
import java.util.function.Supplier;

/**
 * Builds type-guarded JSON predicates with independently bound path components and values.
 *
 * @since 0.1.0
 */
final class JsonPredicate {
    private final CollectionDefinition collection;
    private final Map<String, Object> templates;
    private final Function<Object, String> bind;

    JsonPredicate(
            CollectionDefinition definition, Map<String, Object> values, Function<Object, String> bind) {
        collection = definition;
        templates = values;
        this.bind = bind;
    }

    boolean isJson(FilterNode node) {
        if (node.operation.equals("path")) {
            return true;
        }
        if (!node.operation.equals("field")) {
            return false;
        }
        Optional<FieldDefinition> field = declared(String.class.cast(node.value));
        return field.map(f -> f.getType() == DataType.JSON || f.getType() == DataType.Array)
                .orElse(collection.hasDynamic());
    }

    private Optional<FieldDefinition> declared(String name) {
        Optional<FieldDefinition> field =
                collection.fields().stream().filter(f -> f.getName().equals(name)).findFirst();
        Checks.require(
                !field.isPresent() || !field.get().isFunctionOutput(),
                "Generated function outputs cannot be filtered");
        return field;
    }

    String comparison(FilterNode node) {
        FilterNode left = node.children.get(0);
        FilterNode right = node.children.get(1);
        String operator =
                node.operation.equals("==")
                        ? "="
                        : node.operation.equals("!=") ? "<>" : node.operation;
        Checks.require(
                Arrays.asList("=", "<>", ">", ">=", "<", "<=").contains(operator),
                "Unsupported JSON comparison");
        return comparison(operator, () -> operand(left, right), () -> operand(right, left));
    }

    private static String comparison(String operator, Supplier<String> left, Supplier<String> right) {
        // Render each occurrence separately so its bindings follow SQL placeholder order.
        boolean hasOrdering = !operator.equals("=") && !operator.equals("<>");
        String guard =
                hasOrdering
                        ? "pg_catalog.jsonb_typeof("
                                + left.get()
                                + ") IN ('number','string') AND "
                        : "";
        return "("
                + guard
                + "pg_catalog.jsonb_typeof("
                + left.get()
                + ") = pg_catalog.jsonb_typeof("
                + right.get()
                + ") AND "
                + left.get()
                + " "
                + operator
                + " "
                + right.get()
                + ")";
    }

    String membership(FilterNode node) {
        FilterNode left = node.children.get(0);
        List<Object> values = FilterCompiler.membershipValues(node.children.get(1), templates, true);
        if (values.isEmpty()) {
            return node.operation.equals("in") ? "FALSE" : "(" + exists(left) + ")";
        }
        boolean negated = !node.operation.equals("in");
        String present = negated ? exists(left) : "";
        List<String> terms = new ArrayList<>();
        for (Object value : values) {
            terms.add(comparison("=", () -> target(left), () -> bindLiteral(value, left)));
        }
        String result = "(" + String.join(" OR ", terms) + ")";
        return negated ? "(" + present + " AND NOT " + result + ")" : result;
    }

    String like(FilterNode node) {
        Object pattern = value(node.children.get(1));
        Checks.require(pattern instanceof String, "JSON LIKE requires a string pattern");
        FilterNode left = node.children.get(0);
        return "(pg_catalog.jsonb_typeof("
                + target(left)
                + ")='string' AND "
                + text(target(left))
                + " LIKE "
                + bind.apply(pattern)
                + ")";
    }

    String nullCheck(FilterNode node) {
        FilterNode child = node.children.get(0);
        String missing =
                "("
                        + target(child)
                        + " IS NULL OR pg_catalog.jsonb_typeof("
                        + target(child)
                        + ") = 'null')";
        return node.operation.equals("isnull") ? missing : "(NOT " + missing + ")";
    }

    String exists(FilterNode node) {
        return "COALESCE(pg_catalog.jsonb_typeof(" + target(node) + ") <> 'null', FALSE)";
    }

    String function(FilterNode node) {
        String name = String.class.cast(node.value);
        boolean hasLength = name.equals("array_length") || name.equals("json_array_length");
        Checks.require(
                node.children.size() == (hasLength ? 1 : 2), "Invalid filter function arity");
        FilterNode target = node.children.get(0);
        DataType type = targetType(target);
        Checks.require(isJson(target), "Function requires JSON or ARRAY");
        Checks.require(
                type == DataType.JSON || type == DataType.Array,
                "Function requires an array-valued operand");
        Checks.require(
                !name.startsWith("array_") || type == DataType.Array,
                "ARRAY function requires a declared ARRAY field");
        if (hasLength) {
            return "(CASE WHEN pg_catalog.jsonb_typeof("
                    + target(target)
                    + ")='array' THEN pg_catalog.jsonb_array_length("
                    + target(target)
                    + ") ELSE NULL END)";
        }
        Checks.require(
                Arrays.asList(
                                "array_contains",
                                "array_contains_all",
                                "array_contains_any",
                                "json_contains",
                                "json_contains_all",
                                "json_contains_any")
                        .contains(name),
                "Unknown filter function");
        return contains(target, name, node.children.get(1));
    }

    private String contains(FilterNode node, String name, FilterNode argument) {
        String guard = "(CASE WHEN pg_catalog.jsonb_typeof(" + target(node) + ")='array' THEN ";
        return guard + containsValues(node, name, argument) + " ELSE NULL END)";
    }

    private String containsValues(FilterNode node, String name, FilterNode argument) {
        boolean hasList = name.endsWith("_all") || name.endsWith("_any");
        List<Object> values = hasList
                ? FilterCompiler.membershipValues(argument, templates, true)
                : java.util.Collections.singletonList(value(argument));
        List<String> terms = new ArrayList<>();
        for (Object value : values) {
            Object typed =
                    targetType(node) == DataType.Array
                            ? FilterCompiler.convert(value, arrayElement(node))
                            : value;
            String encoded = json(typed);
            terms.add(
                    "EXISTS (SELECT 1 FROM pg_catalog.jsonb_array_elements("
                            + target(node)
                            + ") AS \"_og_element\"(\"v\") WHERE \"v\"="
                            + bind.apply(encoded)
                            + "::jsonb)");
        }
        String predicate =
                terms.isEmpty()
                        ? (name.endsWith("_any") ? "FALSE" : "TRUE")
                        : "(" + String.join(name.endsWith("_any") ? " OR " : " AND ", terms) + ")";
        return predicate;
    }

    private String operand(FilterNode node, FilterNode counterpart) {
        if (isJson(node)) {
            return target(node);
        }
        return bindLiteral(value(node), counterpart);
    }

    private String bindLiteral(Object literal, FilterNode counterpart) {
        Object converted = literal;
        if (isJson(counterpart)) {
            DataType type = targetType(counterpart);
            if (type != DataType.JSON && type != DataType.Array) {
                converted = FilterCompiler.convert(literal, type);
            }
        }
        return bind.apply(json(converted)) + "::jsonb";
    }

    private String json(Object value) {
        Checks.require(value != null, "Use IS NULL rather than a null comparison value");
        com.google.gson.JsonElement encoded =
                new com.google.gson.GsonBuilder()
                        .serializeSpecialFloatingPointValues()
                        .create()
                        .toJsonTree(value);
        Checks.json(encoded);
        return encoded.toString();
    }

    private String target(FilterNode node) {
        if (node.operation.equals("path")) {
            DataType parent = targetType(node.children.get(0));
            Checks.require(
                    parent == DataType.JSON || parent == DataType.Array,
                    "Scalar ARRAY elements cannot be indexed");
            Object key = pathKey(node.value);
            Checks.require(
                    parent != DataType.Array || key instanceof Integer,
                    "ARRAY path requires a numeric index");
            return "(" + target(node.children.get(0)) + " -> " + bind.apply(key) + ")";
        }
        Checks.require(node.operation.equals("field"), "JSON target must be a field or path");
        String name = String.class.cast(node.value);
        Optional<FieldDefinition> declared = declared(name);
        if (declared.isPresent()) {
            DataType type = declared.get().getType();
            Checks.require(
                    type == DataType.JSON || type == DataType.Array,
                    "JSON target requires JSON or ARRAY");
            return PersistentCatalog.quote(declared.get().column());
        }
        Checks.require(collection.hasDynamic(), "Unknown declared field");
        return "(\"_og_dynamic\" -> " + bind.apply(name) + ")";
    }

    private Object pathKey(Object value) {
        if (value instanceof String) {
            return value;
        }
        Checks.require(value instanceof BigDecimal, "JSON path requires a string or integer key");
        try {
            int index = BigDecimal.class.cast(value).intValueExact();
            Checks.require(index >= 0, "JSON path index cannot be negative");
            return index;
        } catch (ArithmeticException failure) {
            Checks.require(false, "JSON path index exceeds its supported range");
            throw new IllegalStateException("Invalid JSON index");
        }
    }

    private DataType targetType(FilterNode node) {
        if (node.operation.equals("path")) {
            DataType parent = targetType(node.children.get(0));
            return parent == DataType.Array ? arrayElement(node.children.get(0)) : DataType.JSON;
        }
        Checks.require(node.operation.equals("field"), "JSON target must be a field or path");
        return declared(String.class.cast(node.value))
                .map(FieldDefinition::getType)
                .orElse(DataType.JSON);
    }

    private DataType arrayElement(FilterNode node) {
        Checks.require(
                node.operation.equals("field"), "ARRAY function requires a declared ARRAY field");
        return collection.field(String.class.cast(node.value)).getElementType();
    }

    private Object value(FilterNode node) {
        return FilterCompiler.templateValue(node, templates, true);
    }

    private static String text(String expression) {
        return "(('[' || (" + expression + ")::text || ']')::jsonb ->> 0)";
    }
}
