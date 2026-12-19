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

import static org.junit.Assert.assertEquals;

import com.google.gson.JsonParser;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.vector.request.data.SparseFloatVec;

import org.junit.Test;
import org.opengauss.milvus.schema.FieldDefinition;

import java.util.Comparator;
import java.util.SortedMap;
import java.util.TreeMap;

/**
 * Regression coverage for array write and sparse query encoding.
 *
 * @since 0.1.0
 */
public class ArrayAndSparseCodecTest {
    @Test
    public void arrayJsonKeepsExactInt64ValuesInOrder() {
        String values = "[-9223372036854775808,9007199254740993,9223372036854775807]";
        assertEquals(
                values,
                EntityCodec.encode(arrayField(DataType.Int64, 0), JsonParser.parseString(values))
                        .get());
    }

    @Test
    public void sparseQueryUsesNaturalCoordinateOrderAndOmitsSignedZero() {
        SortedMap<Long, Float> values = new TreeMap<>(Comparator.reverseOrder());
        values.put(999999999L, 1.0E-10F);
        values.put(2L, -0.0F);
        values.put(0L, -1.25F);

        assertEquals(
                "{1:-1.25,1000000000:1.0E-10}/1000000000",
                VectorCodec.query(sparseField(), new SparseFloatVec(values)));
    }

    private static FieldDefinition arrayField(DataType elementType, int length) {
        return FieldDefinition.from(
                CreateCollectionReq.FieldSchema.builder()
                        .name("value")
                        .dataType(DataType.Array)
                        .elementType(elementType)
                        .maxCapacity(3)
                        .maxLength(length)
                        .build(),
                100);
    }

    private static FieldDefinition sparseField() {
        return FieldDefinition.from(
                CreateCollectionReq.FieldSchema.builder()
                        .name("value")
                        .dataType(DataType.SparseFloatVector)
                        .build(),
                100);
    }
}
