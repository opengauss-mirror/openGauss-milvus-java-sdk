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
import static org.junit.Assert.assertTrue;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.AddFieldReq;

import org.junit.Test;

/**
 * Verifies schema revisions, retired field identities and immutable old definitions.
 *
 * @since 0.1.0
 */
public class FieldEvolutionTest {
    @Test
    public void removedFieldIdentityIsNeverReusedAndRevisionSurvivesRoundTrip() {
        CollectionDefinition original =
                CollectionDefinition.fromRequest(
                        SchemaTest.request("fields", DataType.Int64, false));
        CollectionDefinition added = original.withAddedField(optional("extra"));
        int retired = added.field("extra").getFieldId();
        assertEquals(2, added.getSchemaRevision());
        CollectionDefinition removed = added.withRemovedField(added.field("extra"));
        CollectionDefinition replacement = removed.withAddedField(optional("replacement"));
        assertTrue(replacement.field("replacement").getFieldId() > retired);
        assertEquals(4, replacement.getSchemaRevision());
        assertEquals(1, original.getSchemaRevision());
        assertEquals(3, original.fields().size());
        assertEquals(4, CollectionDefinition.fromJson(replacement.toJson()).getSchemaRevision());
    }

    @Test
    public void wideningRetainsDefaultAndDoesNotChangePartitionCopies() {
        CollectionDefinition collection =
                CollectionDefinition.fromRequest(
                        SchemaTest.request("widen_default", DataType.Int64, false));
        CollectionDefinition original = CollectionDefinition.fromJson(
                collection.withAddedField(
                        io.milvus.v2.utils.SchemaUtils.convertFieldReqToFieldSchema(
                                AddFieldReq.builder()
                                        .fieldName("label")
                                        .dataType(DataType.VarChar)
                                        .maxLength(4)
                                        .isNullable(true)
                                        .defaultValue("text")
                                        .build()))
                        .withPartitions(false)
                        .withPartition("p1", false)
                        .toJson());
        CollectionDefinition widened = original.withMaxLength("label", 20);
        CollectionDefinition loaded = widened.withPartitionLoading(
                java.util.Collections.singletonList("p1"), true);

        assertEquals(original.field("label").column(), widened.field("label").column());
        assertEquals("text", widened.field("label").getDefaultValue().get());
        assertTrue(widened.field("label").isNullable());
        assertEquals(4, original.field("label").getMaxLength());
        assertEquals(20, loaded.field("label").getMaxLength());
        assertEquals(java.util.Arrays.asList("_default", "p1"), loaded.partitionNames());
        assertTrue(loaded.partitionLoaded("p1"));
        org.junit.Assert.assertFalse(widened.partitionLoaded("p1"));
        org.junit.Assert.assertFalse(original.partitionLoaded("p1"));
    }

    private io.milvus.v2.service.collection.request.CreateCollectionReq.FieldSchema optional(
            String name) {
        return io.milvus.v2.utils.SchemaUtils.convertFieldReqToFieldSchema(
                AddFieldReq.builder()
                        .fieldName(name)
                        .dataType(DataType.Int64)
                        .isNullable(true)
                        .build());
    }
}
