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

import org.opengauss.milvus.schema.Checks;

import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Recursive-descent predicate grammar with explicit nesting and expression-node budgets.
 *
 * @since 0.1.0
 */
final class FilterParser {
    private final FilterLexer lexer;
    private FilterLexer.Token token;
    private int depth;
    private int nodes;
    private int valueDepth;

    FilterParser(String source) {
        lexer = new FilterLexer(source);
        token = lexer.next();
    }

    FilterNode parse() {
        FilterNode result = or();
        Checks.require(token.kind.equals("end"), "Unexpected trailing filter input");
        return result;
    }

    private FilterNode or() {
        FilterNode result = and();
        while (accept("or") || accept("||")) {
            result = node("or", result, and());
        }
        return result;
    }

    private FilterNode and() {
        FilterNode result = not();
        while (accept("and") || accept("&&")) {
            result = node("and", result, not());
        }
        return result;
    }

    private FilterNode not() {
        Checks.require(++depth <= 64, "Filter nesting exceeds 64");
        FilterNode result;
        if (accept("not") || accept("!")) {
            expect("(");
            result = node("not", or());
            expect(")");
        } else {
            result = predicate();
        }
        depth--;
        return result;
    }

    private FilterNode predicate() {
        if (accept("exists")) {
            return node("exists", value());
        }
        FilterNode left = value();
        if (Arrays.asList("==", "!=", ">", ">=", "<", "<=").contains(token.kind)) {
            String operator = token.kind;
            advance();
            return node(operator, left, value());
        }
        if (accept("like")) {
            return node("like", left, value());
        }
        if (accept("is")) {
            boolean isNegated = accept("not");
            expect("null");
            return node(isNegated ? "notnull" : "isnull", left);
        }
        if (accept("not")) {
            expect("in");
            return node("notin", left, value());
        }
        if (accept("in")) {
            return node("in", left, value());
        }
        if (Arrays.asList("or", "and", "not", "exists", "==", "!=", ">", ">=", "<", "<=",
                "like", "isnull", "notnull", "in", "notin").contains(left.operation)) {
            return left;
        }
        return node("boolean", left);
    }

    private FilterNode value() {
        Checks.require(++valueDepth <= 64, "Filter value nesting exceeds 64");
        FilterNode result = arithmetic(1);
        valueDepth--;
        return result;
    }

    private FilterNode arithmetic(int minimum) {
        FilterNode result = unary();
        int precedence = precedence(token.kind);
        while (precedence >= minimum) {
            String operator = token.kind;
            advance();
            FilterNode right = arithmetic(precedence + 1);
            budget();
            result = new FilterNode("arithmetic", operator, Arrays.asList(result, right));
            precedence = precedence(token.kind);
        }
        return result;
    }

    private int precedence(String operator) {
        switch (operator) {
            case "+":
            case "-":
                return 1;
            case "*":
            case "/":
            case "%":
                return 2;
            case "**":
                return 3;
            default:
                return 0;
        }
    }

    private FilterNode unary() {
        if (token.kind.equals("+") || token.kind.equals("-")) {
            String sign = token.kind;
            advance();
            if (token.value instanceof BigDecimal) {
                BigDecimal number = (BigDecimal) token.value;
                advance();
                return leaf("literal", sign.equals("-") ? number.negate() : number);
            }
            budget();
            return new FilterNode("arithmetic", sign, java.util.Collections.singletonList(path()));
        }
        return path();
    }

    private FilterNode path() {
        FilterNode result = atom();
        int pathDepth = 0;
        while (accept("[")) {
            Checks.require(++pathDepth <= 64, "JSON path exceeds 64 steps");
            FilterNode key = value();
            Checks.require(
                    key.operation.equals("literal"), "Paths require literal keys or indexes");
            expect("]");
            result = new FilterNode("path", key.value, java.util.Collections.singletonList(result));
            budget();
        }
        return result;
    }

    private FilterNode atom() {
        FilterLexer.Token current = token;
        if (accept("value")) {
            return leaf("literal", current.value);
        }
        if (accept("true")) {
            return leaf("literal", Boolean.TRUE);
        }
        if (accept("false")) {
            return leaf("literal", Boolean.FALSE);
        }
        if (accept("null")) {
            return leaf("literal", null);
        }
        if (accept("name")) {
            if (accept("(")) {
                return call(current.text);
            }
            return leaf("field", current.text);
        }
        if (accept("(")) {
            FilterNode grouped = or();
            expect(")");
            return grouped.operation.equals("boolean") ? grouped.children.get(0) : grouped;
        }
        if (accept("{")) {
            Checks.require(token.kind.equals("name"), "A template requires a name");
            String name = token.text;
            advance();
            expect("}");
            return leaf("parameter", name);
        }
        if (accept("[")) {
            return list();
        }
        Checks.require(false, "Expected a scalar filter operand");
        throw new IllegalStateException("Invalid operand");
    }

    private FilterNode call(String name) {
        List<FilterNode> arguments = new ArrayList<>();
        if (!accept(")")) {
            do {
                arguments.add(value());
            } while (accept(","));
            expect(")");
        }
        budget();
        return new FilterNode("call", name.toLowerCase(java.util.Locale.ROOT), arguments);
    }

    private FilterNode list() {
        List<FilterNode> values = new ArrayList<>();
        if (!accept("]")) {
            do {
                Checks.require(!token.kind.equals("["), "Nested membership lists are unsupported");
                values.add(value());
            } while (accept(","));
            expect("]");
        }
        budget();
        return new FilterNode("list", null, values);
    }

    private FilterNode leaf(String kind, Object value) {
        budget();
        return new FilterNode(kind, value, java.util.Collections.emptyList());
    }

    private FilterNode node(String kind, FilterNode... values) {
        budget();
        return FilterNode.of(kind, values);
    }

    private void budget() {
        Checks.require(++nodes <= 1024, "Filter exceeds 1024 syntax nodes");
    }

    private boolean accept(String kind) {
        if (!token.kind.equals(kind)) {
            return false;
        }
        advance();
        return true;
    }

    private void expect(String kind) {
        Checks.require(accept(kind), "Unexpected filter token");
    }

    private void advance() {
        token = lexer.next();
    }
}
