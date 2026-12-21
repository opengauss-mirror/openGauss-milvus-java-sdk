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
import java.util.Arrays;
import java.util.HashSet;
import java.util.Locale;
import java.util.Set;

/**
 * Bounded Milvus expression lexer; SQL comments and arbitrary SQL tokens are never accepted.
 *
 * @since 0.1.0
 */
final class FilterLexer {
    private static final Set<String> WORDS =
            new HashSet<>(
                    Arrays.asList("and", "or", "not", "in", "is", "null", "like", "true", "false", "exists"));

    private final String source;
    private int position;
    private int count;

    FilterLexer(String text) {
        Checks.require(text.length() <= 65536, "Filter text exceeds 65536 characters");
        source = text;
    }

    Token next() {
        Checks.require(++count <= 4096, "Filter token budget exceeded");
        while (position < source.length() && Character.isWhitespace(source.charAt(position))) {
            position++;
        }
        if (position == source.length()) {
            return new Token("end", "", null);
        }
        int nextCodePoint = source.codePointAt(position);
        if (Character.isLetter(nextCodePoint) || nextCodePoint == '_') {
            return word();
        }
        char next = source.charAt(position);
        if ((next >= '0' && next <= '9') || next == '.') {
            return number();
        }
        if (next == '\'' || next == '"') {
            return string();
        }
        position++;
        String one = String.valueOf(next);
        if (position < source.length()) {
            String two = one + source.charAt(position);
            if (Arrays.asList("==", "!=", ">=", "<=", "&&", "||", "**").contains(two)) {
                position++;
                return new Token(two, two, null);
            }
        }
        Checks.require(
                "()[]{},<>!-+*/%".contains(one), "Invalid filter token at position " + (position - 1));
        return new Token(one, one, null);
    }

    private Token word() {
        int start = position;
        int first = source.codePointAt(position);
        position += Character.charCount(first);
        while (position < source.length()) {
            int codePoint = source.codePointAt(position);
            if (!Character.isLetter(codePoint) && !Character.isDigit(codePoint) && codePoint != '_') {
                break;
            }
            position += Character.charCount(codePoint);
        }
        String value = source.substring(start, position);
        String lowered = value.toLowerCase(Locale.ROOT);
        return new Token(WORDS.contains(lowered) ? lowered : "name", value, null);
    }

    private Token number() {
        int start = position++;
        while (position < source.length()) {
            char item = source.charAt(position);
            char previous = source.charAt(position - 1);
            if (isNumberPart(item, previous)) {
                position++;
            } else {
                break;
            }
        }
        String value = source.substring(start, position);
        try {
            return new Token("value", value, new BigDecimal(value));
        } catch (NumberFormatException failure) {
            Checks.require(false, "Invalid filter number at position " + start);
            throw new IllegalStateException("Invalid number");
        }
    }

    private boolean isNumberPart(char item, char previous) {
        if (Character.isDigit(item) || ".eE".indexOf(item) >= 0) {
            return true;
        }
        boolean hasSign = item == '+' || item == '-';
        return hasSign && (previous == 'e' || previous == 'E');
    }

    private Token string() {
        char quote = source.charAt(position++);
        StringBuilder value = new StringBuilder();
        while (position < source.length()) {
            char item = source.charAt(position++);
            if (item == quote) {
                return new Token("value", value.toString(), value.toString());
            }
            Checks.require(item >= 32, "Unescaped control character in filter string");
            if (item == '\\') {
                value.append(escape());
            } else {
                value.append(item);
            }
        }
        Checks.require(false, "Unterminated filter string");
        throw new IllegalStateException("Unterminated string");
    }

    private char escape() {
        Checks.require(position < source.length(), "Unterminated filter escape");
        char item = source.charAt(position++);
        switch (item) {
            case 'n':
                return '\n';
            case 'r':
                return '\r';
            case 't':
                return '\t';
            case 'b':
                return '\b';
            case 'f':
                return '\f';
            case 'u':
                return unicode();
            case '\\':
            case '\'':
            case '"':
            case '/':
                return item;
            default:
                Checks.require(false, "Unsupported filter string escape");
                throw new IllegalStateException("Invalid escape");
        }
    }

    private char unicode() {
        Checks.require(position + 4 <= source.length(), "Incomplete Unicode escape");
        String digits = source.substring(position, position + 4);
        position += 4;
        try {
            return (char) Integer.parseInt(digits, 16);
        } catch (NumberFormatException failure) {
            Checks.require(false, "Invalid Unicode escape");
            throw new IllegalStateException("Invalid Unicode");
        }
    }

    static final class Token {
        final String kind;
        final String text;
        final Object value;

        Token(String type, String lexeme, Object scalar) {
            kind = type;
            text = lexeme;
            value = scalar;
        }
    }
}
