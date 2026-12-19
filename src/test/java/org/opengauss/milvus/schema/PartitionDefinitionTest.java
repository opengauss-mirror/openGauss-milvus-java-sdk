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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.AddFieldReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;

import java.util.Collections;

/**
 * Verifies partition metadata remains independent of schema revision and field allocation.
 *
 * @since 0.1.0
 */
public class PartitionDefinitionTest {
    @Test
    public void partitionEnablementKeepsIdentityAndIndependentLoadStates() {
        CollectionDefinition original =
                CollectionDefinition.fromRequest(
                        SchemaTest.request("parts", DataType.Int64, false));
        CollectionDefinition partitioned =
                original.withPartitions(false).withPartition("first", true);
        assertFalse(original.hasPartitionStorage());
        assertTrue(partitioned.hasPartitionStorage());
        assertEquals(1, partitioned.getSchemaRevision());
        assertFalse(partitioned.partitionLoaded("_default"));
        assertTrue(partitioned.partitionLoaded("first"));
        CollectionDefinition released =
                partitioned.withPartitionLoading(Collections.singletonList("first"), false);
        assertFalse(released.partitionLoaded("first"));
        assertTrue(partitioned.partitionLoaded("first"));
        assertEquals(original.getCollectionId(), released.getCollectionId());
    }

    @Test
    public void fieldEvolutionNeverDowngradesPartitionMetadata() {
        CollectionDefinition original =
                CollectionDefinition.fromRequest(
                        SchemaTest.request("evolve_parts", DataType.Int64, false));
        CollectionDefinition field =
                original.withAddedField(
                        io.milvus.v2.utils.SchemaUtils.convertFieldReqToFieldSchema(
                                AddFieldReq.builder()
                                        .fieldName("added")
                                        .dataType(DataType.Int64)
                                        .isNullable(true)
                                        .build()));
        CollectionDefinition updated = field.withPartitions(true);
        assertTrue(updated.hasPartitionStorage());
        assertEquals(2, updated.getSchemaRevision());
        CollectionDefinition removed = updated.withRemovedField(updated.field("added"));
        CollectionDefinition next =
                removed.withAddedField(
                        io.milvus.v2.utils.SchemaUtils.convertFieldReqToFieldSchema(
                                AddFieldReq.builder()
                                        .fieldName("new_field")
                                        .dataType(DataType.Int64)
                                        .isNullable(true)
                                        .build()));
        assertTrue(next.hasPartitionStorage());
        assertTrue(next.partitionLoaded("_default"));
        assertTrue(next.field("new_field").getFieldId() > field.field("added").getFieldId());
        assertEquals(4, next.getSchemaRevision());
    }

    @Test
    public void defaultAndUnknownLoadTargetsNeverMutateTheOriginal() {
        CollectionDefinition definition =
                CollectionDefinition.fromRequest(
                                SchemaTest.request("protect_parts", DataType.Int64, false))
                        .withPartitions(false)
                        .withPartition("first", false);
        assertThrows(OpenGaussMilvusException.class, () -> definition.withoutPartition("_default"));
        assertThrows(
                OpenGaussMilvusException.class,
                () -> definition.withPartitionLoading(Collections.singletonList("missing"), true));
        assertEquals(2, definition.partitionNames().size());
        assertFalse(definition.partitionLoaded("first"));
    }
}
