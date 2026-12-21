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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.GetLoadStateReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.SchemaTest;

/**
 * Real-database exact-index registration and durable load-state checks.
 *
 * @since 0.1.0
 */
public class IndexIT {
    @Test
    public void flushConfirmsCommittedRowsWithoutLoadingAndRejectsInvalidLists() {
        String name = "flush_committed";
        OpenGaussMilvusClient client = IntegrationSupport.client();
        try {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            client.insert(
                    io.milvus.v2.service.vector.request.InsertReq.builder()
                            .collectionName(name)
                            .data(
                                    java.util.Collections.singletonList(
                                            InsertIT.row(1L, "committed")))
                            .build());
            io.milvus.v2.service.utility.request.FlushReq request =
                    io.milvus.v2.service.utility.request.FlushReq.builder()
                            .collectionNames(java.util.Collections.singletonList(name))
                            .waitFlushedTimeoutMs(30000L)
                            .build();
            client.flush(request);
            assertEquals(
                    Boolean.FALSE,
                    client.getLoadState(GetLoadStateReq.builder().collectionName(name).build()));
            assertEquals(
                    1L,
                    client.getCollectionStats(
                                    io.milvus.v2.service.collection.request.GetCollectionStatsReq
                                            .builder()
                                            .collectionName(name)
                                            .build())
                            .getNumOfEntities()
                            .longValue());
            assertRejectedFlush(client);
            client.close();
            org.junit.Assert.assertThrows(
                    OpenGaussMilvusException.class, () -> client.flush(request));
        } finally {
            client.close();
        }
    }

    private void assertRejectedFlush(OpenGaussMilvusClient client) {
        org.junit.Assert.assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        client.flush(
                                io.milvus.v2.service.utility.request.FlushReq.builder().build()));
        org.junit.Assert.assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        client.flush(
                                io.milvus.v2.service.utility.request.FlushReq.builder()
                                        .collectionNames(
                                                java.util.Collections.singletonList(
                                                        "missing_flush"))
                                        .build()));
        org.junit.Assert.assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        client.flush(
                                io.milvus.v2.service.utility.request.FlushReq.builder()
                                        .collectionNames(
                                                java.util.Collections.singletonList(
                                                        "flush_committed"))
                                        .waitFlushedTimeoutMs(-1L)
                                        .build()));
    }

    @Test
    public void quickCreateRegistersExactIndexBeforeAutomaticLoad() throws Exception {
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            client.createCollection(
                    io.milvus.v2.service.collection.request.CreateCollectionReq.builder()
                            .collectionName("quick_collection")
                            .dimension(2)
                            .enableDynamicField(false)
                            .primaryFieldName("key")
                            .vectorFieldName("embedding")
                            .metricType("IP")
                            .build());
            assertEquals(
                    Boolean.TRUE,
                    client.getLoadState(
                            GetLoadStateReq.builder().collectionName("quick_collection").build()));
        }
    }

    @Test
    public void flatIndexAndLoadStateSurviveClients() {
        String name = "indexed_collection";
        GetLoadStateReq stateReq = GetLoadStateReq.builder().collectionName(name).build();
        try (OpenGaussMilvusClient writer = IntegrationSupport.client()) {
            writer.createCollection(SchemaTest.request(name, DataType.Int64, false));
            assertEquals(Boolean.FALSE, writer.getLoadState(stateReq));
            assertThrows(OpenGaussMilvusException.class, () -> SchemaDsl.load(writer, name));
            assertEquals(Boolean.FALSE, writer.getLoadState(stateReq));
            writer.createIndex(SchemaDsl.createIndexReq(
                    name, SchemaDsl.flatIndex("embedding", IndexParam.MetricType.COSINE)));
            SchemaDsl.load(writer, name);
        }
        try (OpenGaussMilvusClient verifier = IntegrationSupport.client()) {
            assertEquals(Boolean.TRUE, verifier.getLoadState(stateReq));
            SchemaDsl.release(verifier, name);
            assertEquals(Boolean.FALSE, verifier.getLoadState(stateReq));
        }
    }
}
