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

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Immutable SQL predicate and ordered JDBC values generated from a validated expression.
 *
 * @since 0.1.0
 */
public final class SqlFilter {
    private final String sql;
    private final List<Object> parameters;
    private final java.util.OptionalLong directKeyCount;

    SqlFilter(String text, List<Object> values) {
        this(text, values, java.util.OptionalLong.empty());
    }

    SqlFilter(String text, List<Object> values, java.util.OptionalLong count) {
        directKeyCount = count;
        sql = text;
        parameters = Collections.unmodifiableList(new ArrayList<>(values));
    }

    /**
     * Returns generated SQL containing placeholders instead of caller values.
     *
     * @return the validated predicate text
     */
    public String sql() {
        return sql;
    }

    /**
     * Returns bound values in placeholder order.
     *
     * @return the immutable ordered scalar values
     */
    public List<Object> parameters() {
        return parameters;
    }

    /**
     * Returns the distinct submitted key count for a direct primary-key equality or IN predicate.
     *
     * @return a count only when the entire predicate is a direct primary-key selection
     */
    public java.util.OptionalLong directKeyCount() {
        return directKeyCount;
    }
}
