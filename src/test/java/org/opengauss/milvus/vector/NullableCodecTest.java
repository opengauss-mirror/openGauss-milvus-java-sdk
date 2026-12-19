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
import static org.junit.Assert.assertThrows;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.CreateCollectionReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.FieldDefinition;

/**
 * Nullable and default values must survive metadata round trips without losing false or zero.
 *
 * @since 0.1.0
 */
public class NullableCodecTest {
    @Test
    public void nullableAndDefaultValuesUseOfficialNullPrecedence() {
        FieldDefinition nullable = field(true, null, DataType.Int64);
        assertEquals(
                null, EntityCodec.encode(nullable, com.google.gson.JsonNull.INSTANCE).orElse(null));
        assertEquals(null, EntityCodec.encode(nullable, null).orElse(null));
        assertEquals(
                Long.valueOf(0),
                EntityCodec.encode(field(false, 0L, DataType.Int64), null).orElse(null));
        assertEquals(
                Boolean.FALSE,
                EntityCodec.encode(field(true, false, DataType.Bool), null).orElse(null));
        assertEquals(
                Long.valueOf(9007199254740993L),
                EntityCodec.encode(field(false, 9007199254740993L, DataType.Int64), null)
                        .orElse(null));
        assertEquals(Boolean.TRUE, nullable.toPublicField().getIsNullable());
    }

    @Test
    public void invalidDefaultDeclarationsAreRejectedBeforeDdl() {
        assertThrows(OpenGaussMilvusException.class, () -> field(false, "中文", DataType.VarChar));
        assertThrows(OpenGaussMilvusException.class, () -> field(false, Float.NaN, DataType.Float));
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        FieldDefinition.from(
                                CreateCollectionReq.FieldSchema.builder()
                                        .name("id")
                                        .dataType(DataType.Int64)
                                        .isPrimaryKey(true)
                                        .isNullable(true)
                                        .build(),
                                100));
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        FieldDefinition.from(
                                CreateCollectionReq.FieldSchema.builder()
                                        .name("vector")
                                        .dataType(DataType.FloatVector)
                                        .dimension(2)
                                        .isNullable(true)
                                        .build(),
                                100));
    }

    private FieldDefinition field(boolean isNullable, Object value, DataType type) {
        return FieldDefinition.from(
                CreateCollectionReq.FieldSchema.builder()
                        .name("value")
                        .dataType(type)
                        .maxLength(3)
                        .isNullable(isNullable)
                        .defaultValue(value)
                        .build(),
                100);
    }
}
