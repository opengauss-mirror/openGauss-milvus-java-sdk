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

package org.opengauss.milvus;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import io.milvus.v2.service.vector.request.GetReq;

import org.junit.Test;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;

/**
 * Guards the actual public DTO and generic future signatures used when migrating client imports.
 *
 * @since 0.1.0
 */
public class PublicApiContractTest {
    @Test
    public void closedClientRejectsEmptyGetBeforeTheOfficialServiceNoOp() {
        OpenGaussMilvusClient client = TestConnections.client(ConnectionTest.source("closed_empty_get"));
        client.close();
        for (List<Object> ids : Arrays.asList(null, Collections.<Object>emptyList())) {
            GetReq request = GetReq.builder().collectionName("not_created").ids(ids).build();
            OpenGaussMilvusException synchronous = assertThrows(
                    OpenGaussMilvusException.class, () -> client.get(request));
            assertEquals("not_started", synchronous.getCommitOutcome());
            ExecutionException asynchronous = assertThrows(ExecutionException.class,
                    () -> client.getAsync(request).get(5, TimeUnit.SECONDS));
            assertTrue(asynchronous.getCause() instanceof OpenGaussMilvusException);
            assertEquals("not_started",
                    ((OpenGaussMilvusException) asynchronous.getCause()).getCommitOutcome());
        }
    }

    @Test
    public void nullReadRequestsUseTheSameErrorCategoryForSyncAndAsync() {
        try (OpenGaussMilvusClient client = TestConnections.client(ConnectionTest.source("null_reads"))) {
            org.junit.Assert.assertThrows(OpenGaussMilvusException.class, () -> client.get(null));
            org.junit.Assert.assertThrows(OpenGaussMilvusException.class, () -> client.query(null));
            org.junit.Assert.assertThrows(OpenGaussMilvusException.class, () -> client.search(null));
            org.junit.Assert.assertThrows(OpenGaussMilvusException.class, () -> client.hybridSearch(null));
            for (java.util.concurrent.CompletableFuture<?> future : Arrays.asList(
                    client.getAsync(null), client.queryAsync(null), client.searchAsync(null),
                    client.hybridSearchAsync(null))) {
                java.util.concurrent.ExecutionException failure = org.junit.Assert.assertThrows(
                        java.util.concurrent.ExecutionException.class, future::get);
                assertTrue(failure.getCause() instanceof OpenGaussMilvusException);
                assertEquals("not_started",
                        ((OpenGaussMilvusException) failure.getCause()).getCommitOutcome());
            }
        }
    }
}
