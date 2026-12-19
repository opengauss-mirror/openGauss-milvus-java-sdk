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

package org.opengauss.milvus.integration;

import static org.junit.Assert.assertThrows;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.SchemaTest;

/**
 * Checks independent vector dimensions and a versioned schema boundary for hybrid routes.
 *
 * @since 0.1.0
 */
public class MultiVectorDefinitionTest {
    @Test
    public void moreThanFourVectorFieldsIsRejectedBeforeStorage() {
        CreateCollectionReq request = SchemaTest.request("too_many_vectors", DataType.Int64, false);
        for (int index = 0; index < 4; index++) {
            addVector(request, "extra_" + index, 2);
        }
        assertThrows(
                OpenGaussMilvusException.class, () -> CollectionDefinition.fromRequest(request));
    }

    private static void addVector(CreateCollectionReq request, String name, int dimension) {
        request.getCollectionSchema()
                .addField(
                        AddFieldReq.builder()
                                .fieldName(name)
                                .dataType(DataType.FloatVector)
                                .dimension(dimension)
                                .build());
    }
}
