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

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Internal syntax tree; operators are selected by the grammar rather than caller SQL.
 *
 * @since 0.1.0
 */
final class FilterNode {
    final String operation;
    final Object value;
    final List<FilterNode> children;

    FilterNode(String operator, Object scalar, List<FilterNode> operands) {
        operation = operator;
        value = scalar;
        children = Collections.unmodifiableList(operands);
    }

    static FilterNode of(String operator, FilterNode... operands) {
        return new FilterNode(operator, null, Arrays.asList(operands));
    }
}
