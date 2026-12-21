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

import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;

/**
 * Compiles supported Milvus scalar predicates to quoted internal columns and JDBC bindings.
 *
 * @since 0.1.0
 */
public final class FilterCompiler {
    private static final EnumSet<DataType> NUMERIC =
            EnumSet.of(
                    DataType.Int8,
                    DataType.Int16,
                    DataType.Int32,
                    DataType.Int64,
                    DataType.Float,
                    DataType.Double);

    private final CollectionDefinition collection;
    private final Map<String, Object> templates;
    private final List<Object> parameters = new ArrayList<>();
    private final JsonPredicate structured;

    private FilterCompiler(CollectionDefinition definition, Map<String, Object> values) {
        collection = definition;
        templates = values == null ? Collections.emptyMap() : values;
        structured = new JsonPredicate(collection, templates, this::bind);
    }

    /**
     * Parses the entire expression before emitting a bounded parameterized predicate.
     *
     * @param collection the validated persistent collection schema
     * @param source the Milvus expression text, or empty for an unfiltered operation
     * @param templates the official filterTemplateValues dictionary
     * @return generated SQL and its immutable ordered values
     */
    public static SqlFilter compile(
            CollectionDefinition collection, String source, Map<String, Object> templates) {
        if (source == null || source.trim().isEmpty()) {
            return new SqlFilter("TRUE", Collections.emptyList());
        }
        Checks.require(source.length() <= 65536, "Filter text exceeds 65536 characters");
        FilterCompiler compiler = new FilterCompiler(collection, templates);
        FilterNode node = new FilterParser(source).parse();
        String sql = compiler.predicate(node);
        return new SqlFilter(sql, compiler.parameters, compiler.directKeyCount(node));
    }

    private java.util.OptionalLong directKeyCount(FilterNode node) {
        if (!node.operation.equals("in") && !node.operation.equals("==")) {
            return java.util.OptionalLong.empty();
        }
        FilterNode left = node.children.get(0);
        FilterNode right = node.children.get(1);
        if (node.operation.equals("==") && isPrimary(right)) {
            left = right;
            right = node.children.get(0);
        }
        if (!isPrimary(left)
                || (node.operation.equals("==")
                        && !right.operation.equals("literal")
                        && !right.operation.equals("parameter"))) {
            return java.util.OptionalLong.empty();
        }
        List<Object> values = node.operation.equals("in")
                ? membershipValues(right, templates, false)
                : Collections.singletonList(value(right));
        java.util.Set<Object> distinct = new java.util.HashSet<>();
        for (Object item : values) {
            distinct.add(convert(item, collection.primary().getType()));
        }
        return java.util.OptionalLong.of(distinct.size());
    }

    private boolean isPrimary(FilterNode node) {
        return node.operation.equals("field") && collection.primary().getName().equals(node.value);
    }

    private String predicate(FilterNode node) {
        switch (node.operation) {
            case "and":
            case "or":
                return "("
                        + predicate(node.children.get(0))
                        + " "
                        + node.operation.toUpperCase(java.util.Locale.ROOT)
                        + " "
                        + predicate(node.children.get(1))
                        + ")";
            case "not":
                return "(NOT " + predicate(node.children.get(0)) + ")";
            case "exists":
                return structured.exists(node.children.get(0));
            case "isnull":
            case "notnull":
                if (structured.isJson(node.children.get(0))) {
                    return structured.nullCheck(node);
                }
                return "("
                        + operand(node.children.get(0), type(node.children.get(0)))
                        + (node.operation.equals("isnull") ? " IS NULL)" : " IS NOT NULL)");
            case "in":
            case "notin":
                return membership(node);
            case "like":
                return like(node);
            case "boolean":
                if (node.children.get(0).operation.equals("call")) {
                    Checks.require(
                            type(node.children.get(0)) == DataType.Bool,
                            "Predicate function must return Boolean");
                    return structured.function(node.children.get(0));
                }
                Checks.require(
                        !node.children.get(0).operation.equals("field"),
                        "Boolean fields require an explicit comparison");
                return operand(node.children.get(0), DataType.Bool);
            default:
                return comparison(node);
        }
    }

    private String comparison(FilterNode node) {
        if (structured.isJson(node.children.get(0)) || structured.isJson(node.children.get(1))) {
            return structured.comparison(node);
        }
        Checks.require(
                Arrays.asList("==", "!=", ">", ">=", "<", "<=").contains(node.operation),
                "Unsupported comparison");
        FilterNode left = node.children.get(0);
        FilterNode right = node.children.get(1);
        DataType expected;
        if (left.operation.equals("arithmetic") || right.operation.equals("arithmetic")) {
            expected = numericResult(type(left), type(right));
        } else {
            expected = left.operation.equals("field") || left.operation.equals("call")
                    ? type(left) : type(right);
        }
        if (expected == DataType.Bool) {
            Checks.require(
                    node.operation.equals("==") || node.operation.equals("!="),
                    "Boolean ordering is unsupported");
        }
        String operator =
                node.operation.equals("==")
                        ? "="
                        : node.operation.equals("!=") ? "<>" : node.operation;
        return "("
                + operand(left, expected)
                + " "
                + operator
                + " "
                + operand(right, expected)
                + ")";
    }

    private String membership(FilterNode node) {
        if (structured.isJson(node.children.get(0))) {
            return structured.membership(node);
        }
        FilterNode left = node.children.get(0);
        DataType expected = type(left);
        List<Object> values = membershipValues(node.children.get(1), templates, false);
        if (values.isEmpty()) {
            return node.operation.equals("in")
                    ? "FALSE"
                    : "(" + operand(left, expected) + " IS NOT NULL)";
        }
        String field = operand(left, expected);
        List<String> bindings = new ArrayList<>();
        for (Object value : values) {
            bindings.add(bind(convert(value, expected)));
        }
        return "("
                + field
                + (node.operation.equals("in") ? " IN (" : " NOT IN (")
                + String.join(",", bindings)
                + "))";
    }

    private String like(FilterNode node) {
        if (structured.isJson(node.children.get(0))) {
            return structured.like(node);
        }
        Checks.require(
                type(node.children.get(0)) == DataType.VarChar, "LIKE requires a VarChar field");
        return "("
                + operand(node.children.get(0), DataType.VarChar)
                + " LIKE "
                + operand(node.children.get(1), DataType.VarChar)
                + ")";
    }

    private String operand(FilterNode node, DataType expected) {
        if (node.operation.equals("arithmetic")) {
            Checks.require(NUMERIC.contains(expected), "Arithmetic requires numeric operands");
            return arithmetic(node);
        }
        if (node.operation.equals("call")) {
            Checks.require(type(node) == expected, "Filter function type is incompatible");
            return structured.function(node);
        }
        Checks.require(
                expected == DataType.Bool
                        || expected == DataType.VarChar
                        || NUMERIC.contains(expected),
                "Only supported scalar fields can be filtered in this increment");
        if (node.operation.equals("field")) {
            DataType actual = type(node);
            Checks.require(
                    actual == expected || (NUMERIC.contains(actual) && NUMERIC.contains(expected)),
                    "Filter field types are incompatible");
            return PersistentCatalog.quote(
                    collection.field(String.class.cast(node.value)).column());
        }
        return bind(convert(value(node), expected));
    }

    private String arithmetic(FilterNode node) {
        if (!(node.value instanceof String)) {
            throw new IllegalStateException("Arithmetic node is missing its operator");
        }
        String operator = (String) node.value;
        DataType result = operator.equals("**") ? DataType.Double : arithmeticOperandType(node);
        String cast = result == DataType.Int64 ? "::bigint"
                : operator.equals("%") ? "::numeric" : "::double precision";
        FilterNode first = node.children.get(0);
        String left = arithmeticOperand(first, result, cast);
        if (node.children.size() == 1) {
            return "(" + operator + " " + left + ")";
        }
        String right = arithmeticOperand(node.children.get(1), result, cast);
        return "(" + left + " " + (operator.equals("**") ? "^" : operator) + " " + right + ")";
    }

    private String arithmeticOperand(FilterNode node, DataType result, String cast) {
        String value = operand(node, result);
        return node.operation.equals("arithmetic") && type(node) == result
                && !"%".equals(node.value) && !"::numeric".equals(cast) ? value : value + cast;
    }

    private static DataType numericResult(DataType left, DataType right) {
        Checks.require(NUMERIC.contains(left) && NUMERIC.contains(right),
                "Arithmetic requires numeric operands");
        return left == DataType.Float || left == DataType.Double
                || right == DataType.Float || right == DataType.Double ? DataType.Double : DataType.Int64;
    }

    private DataType arithmeticOperandType(FilterNode node) {
        DataType left = type(node.children.get(0));
        DataType right = node.children.size() == 1 ? left : type(node.children.get(1));
        return numericResult(left, right);
    }

    private DataType type(FilterNode node) {
        if (node.operation.equals("arithmetic")) {
            DataType operands = arithmeticOperandType(node);
            return node.value.equals("**") || node.value.equals("/") ? DataType.Double : operands;
        }
        if (node.operation.equals("call")) {
            String name = String.class.cast(node.value);
            return name.equals("array_length") || name.equals("json_array_length")
                    ? DataType.Int64
                    : DataType.Bool;
        }
        if (node.operation.equals("field")) {
            org.opengauss.milvus.schema.FieldDefinition field =
                    collection.field(String.class.cast(node.value));
            Checks.require(
                    !field.isFunctionOutput(), "Generated function outputs cannot be filtered");
            return field.getType();
        }
        Object scalar = value(node);
        if (scalar instanceof Boolean) {
            return DataType.Bool;
        }
        if (scalar instanceof String) {
            return DataType.VarChar;
        }
        Checks.require(scalar instanceof Number, "Filter scalar type is unsupported");
        BigDecimal number = new BigDecimal(scalar.toString());
        return number.stripTrailingZeros().scale() <= 0 ? DataType.Int64 : DataType.Double;
    }

    private Object value(FilterNode node) {
        return templateValue(node, templates, false);
    }

    static Object templateValue(FilterNode node, Map<String, Object> templates, boolean isStructured) {
        if (node.operation.equals("parameter")) {
            Checks.require(templates.containsKey(node.value), "A filter template value is missing");
            return templates.get(node.value);
        }
        Checks.require(node.operation.equals("literal"), isStructured
                ? "Structured predicate requires a literal or template"
                : "Expected a literal or template value");
        return node.value;
    }

    static List<Object> membershipValues(
            FilterNode node, Map<String, Object> templates, boolean isStructured) {
        int limit = isStructured ? 256 : 10000;
        List<Object> values = new ArrayList<>();
        if (node.operation.equals("list")) {
            for (FilterNode item : node.children) {
                values.add(templateValue(item, templates, isStructured));
            }
        } else {
            Object supplied = templateValue(node, templates, isStructured);
            Checks.require(supplied instanceof List, isStructured
                    ? "Structured membership requires a list"
                    : "Membership requires a list or list template");
            List<?> suppliedValues = (List<?>) supplied;
            Checks.require(suppliedValues.size() <= limit, "Membership exceeds its value budget");
            values.addAll(suppliedValues);
        }
        Checks.require(values.size() <= limit, isStructured
                ? "Structured membership exceeds 256 values"
                : "Membership exceeds 10000 values");
        return values;
    }

    static Object convert(Object value, DataType expected) {
        Checks.require(value != null, "Use IS NULL instead of a null comparison value");
        if (expected == DataType.Bool) {
            Checks.require(value instanceof Boolean, "Boolean filter value required");
            return value;
        }
        if (expected == DataType.VarChar) {
            Checks.require(value instanceof String, "String filter value required");
            return value;
        }
        Checks.require(
                NUMERIC.contains(expected) && value instanceof Number,
                "Numeric filter value required");
        try {
            return number(new BigDecimal(value.toString()), expected);
        } catch (NumberFormatException | ArithmeticException failure) {
            Checks.require(
                    false, "Numeric filter value is fractional, non-finite or outside range");
            throw new IllegalStateException("Invalid filter number");
        }
    }

    private static Object number(BigDecimal value, DataType expected) {
        if (expected == DataType.Float) {
            float result = value.floatValue();
            Checks.require(Float.isFinite(result), "Float filter value must be finite");
            return result;
        }
        if (expected == DataType.Double) {
            double result = value.doubleValue();
            Checks.require(Double.isFinite(result), "Double filter value must be finite");
            return result;
        }
        switch (expected) {
            case Int8:
                return (long) value.byteValueExact();
            case Int16:
                return (long) value.shortValueExact();
            case Int32:
                return (long) value.intValueExact();
            default:
                return value.longValueExact();
        }
    }

    private String bind(Object value) {
        Checks.require(parameters.size() < 10000, "Filter binding budget exceeded");
        parameters.add(value);
        return "?";
    }
}
