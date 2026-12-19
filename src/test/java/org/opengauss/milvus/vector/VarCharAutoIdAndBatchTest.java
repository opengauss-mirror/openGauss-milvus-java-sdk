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
import static org.junit.Assert.assertTrue;

import io.milvus.v2.common.DataType;
import io.milvus.v2.exception.ErrorCode;
import io.milvus.v2.service.collection.request.CreateCollectionReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.SchemaTest;

/**
 * Verifies VARCHAR AutoID base36/decimal formatting, capacity bounds, and text batch sizing.
 *
 * @since 0.1.0
 */
public class VarCharAutoIdAndBatchTest {
    @Test
    public void formatsDecimalForLengthAtLeastTwentyAndBase36BelowTwenty() {
        assertEquals("1", EntityWriter.formatVarCharAutoId(1L, 20));
        assertEquals("2", EntityWriter.formatVarCharAutoId(2L, 20));
        assertEquals("10", EntityWriter.formatVarCharAutoId(10L, 64));
        assertEquals(Long.toString(Long.MAX_VALUE), EntityWriter.formatVarCharAutoId(Long.MAX_VALUE, 20));

        assertEquals("0", EntityWriter.formatVarCharAutoId(1L, 1));
        assertEquals("9", EntityWriter.formatVarCharAutoId(10L, 1));
        assertEquals("a", EntityWriter.formatVarCharAutoId(11L, 1));
        assertEquals("z", EntityWriter.formatVarCharAutoId(36L, 1));
        assertEquals("10", EntityWriter.formatVarCharAutoId(37L, 2));
        assertEquals("zz", EntityWriter.formatVarCharAutoId(1296L, 2));
        assertEquals("100", EntityWriter.formatVarCharAutoId(1297L, 3));
        assertEquals("0", EntityWriter.formatVarCharAutoId(1L, 19));
        assertEquals("z", EntityWriter.formatVarCharAutoId(36L, 19));
    }

    @Test
    public void rejectsOverflowAndInvalidSequenceArguments() {
        OpenGaussMilvusException overflow1 = assertThrows(
                OpenGaussMilvusException.class, () -> EntityWriter.formatVarCharAutoId(37L, 1));
        assertEquals(ErrorCode.INVALID_PARAMS, overflow1.getErrorCode());

        OpenGaussMilvusException overflow2 = assertThrows(
                OpenGaussMilvusException.class, () -> EntityWriter.formatVarCharAutoId(1297L, 2));
        assertEquals(ErrorCode.INVALID_PARAMS, overflow2.getErrorCode());

        assertThrows(OpenGaussMilvusException.class, () -> EntityWriter.formatVarCharAutoId(0L, 10));
        assertThrows(OpenGaussMilvusException.class, () -> EntityWriter.formatVarCharAutoId(-1L, 20));
        assertThrows(OpenGaussMilvusException.class, () -> EntityWriter.formatVarCharAutoId(1L, 0));
    }

    @Test
    public void computesExactBase36CapacityOnlyUpToLengthTwelve() {
        assertEquals(36L, EntityWriter.varCharAutoIdCapacity(1));
        assertEquals(1296L, EntityWriter.varCharAutoIdCapacity(2));
        assertEquals(46656L, EntityWriter.varCharAutoIdCapacity(3));
        assertEquals(4738381338321616896L, EntityWriter.varCharAutoIdCapacity(12));
        assertEquals(-1L, EntityWriter.varCharAutoIdCapacity(13));
        assertEquals(-1L, EntityWriter.varCharAutoIdCapacity(20));

        EntityWriter.checkVarCharAutoIdBatchCapacity(1, 36);
        assertThrows(
                OpenGaussMilvusException.class,
                () -> EntityWriter.checkVarCharAutoIdBatchCapacity(1, 37));
    }

    @Test
    public void textBatchSizeHonorsRowAndJdbcParameterCaps() {
        assertEquals(500, EntityWriter.textBatchSize(1));
        assertEquals(500, EntityWriter.textBatchSize(4));
        assertEquals(500, EntityWriter.textBatchSize(65));
        assertEquals(496, EntityWriter.textBatchSize(66));
        assertEquals(468, EntityWriter.textBatchSize(70));
        assertEquals(1, EntityWriter.textBatchSize(32767));
        assertEquals(1, EntityWriter.textBatchSize(40000));
    }

    @Test
    public void schemaAcceptsVarCharAutoIdExplicitAndQuickRequests() {
        CollectionDefinition explicit = CollectionDefinition.fromRequest(
                SchemaTest.request("varchar_auto_schema", DataType.VarChar, true));
        assertTrue(explicit.primary().isAutoId());
        assertEquals(DataType.VarChar, explicit.primary().getType());

        CollectionDefinition quick = CollectionDefinition.fromRequest(
                CreateCollectionReq.builder()
                        .collectionName("varchar_auto_quick_schema")
                        .idType(DataType.VarChar)
                        .maxLength(8)
                        .autoID(true)
                        .dimension(2)
                        .build());
        assertTrue(quick.primary().isAutoId());
        assertEquals(DataType.VarChar, quick.primary().getType());
        assertEquals(8, quick.primary().getMaxLength());
    }
}
