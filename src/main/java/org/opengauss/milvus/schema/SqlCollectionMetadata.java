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

import io.milvus.v2.common.ConsistencyLevel;
import java.util.LinkedHashMap;
import java.util.Map;

/** SQL identity and layout state, independent of the logical Milvus schema. */
final class SqlCollectionMetadata {
    String tableName;
    boolean hasStorageMarker;
    long collectionId;
    ConsistencyLevel consistency;
    boolean hasVisibility;
    int nextFieldId;
    int schemaRevision;
    Map<String, Boolean> partitions;

    SqlCollectionMetadata copy() {
        SqlCollectionMetadata value = new SqlCollectionMetadata();
        value.tableName = tableName;
        value.hasStorageMarker = hasStorageMarker;
        value.collectionId = collectionId;
        value.consistency = consistency;
        value.hasVisibility = hasVisibility;
        value.nextFieldId = nextFieldId;
        value.schemaRevision = schemaRevision;
        value.partitions = partitions == null ? null : new LinkedHashMap<>(partitions);
        return value;
    }
}
