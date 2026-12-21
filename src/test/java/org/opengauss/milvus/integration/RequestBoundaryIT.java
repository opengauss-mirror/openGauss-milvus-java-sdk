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
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import io.milvus.grpc.LoadState;
import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.DescribeCollectionReq;
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.collection.request.GetLoadStateReq;
import io.milvus.v2.service.collection.request.HasCollectionReq;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.collection.request.RefreshLoadReq;
import io.milvus.v2.service.collection.request.ReleaseCollectionReq;
import io.milvus.v2.service.collection.response.GetLoadStateResp;
import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.utility.request.GetServerVersionReq;
import io.milvus.v2.service.utility.response.GetServerVersionResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.Collections;

/**
 * Rejects unimplemented official options before changing real collection state.
 *
 * @since 0.1.0
 */
public class RequestBoundaryIT {
    @Test
    public void serverVersionV2UsesTheDatabaseVersion() throws Exception {
        try (OpenGaussMilvusClient client = IntegrationSupport.client();
                Connection observer = IntegrationSupport.observer();
                Statement sql = observer.createStatement();
                ResultSet row = sql.executeQuery("SELECT pg_catalog.version()")) {
            assertTrue(row.next());
            String version = row.getString(1);
            assertEquals(
                    version,
                    client.getServerVersionV2(GetServerVersionReq.builder().build()).getVersion());
            GetServerVersionResp detail =
                    client.getServerVersionV2(GetServerVersionReq.builder().detail(true).build());
            assertEquals(version, detail.getVersion());
            assertNull(detail.getBuildTime());
            assertNull(detail.getGitCommit());
            assertNull(detail.getGoVersion());
            assertNull(detail.getDeployMode());
        }
    }

    @Test
    public void refreshChecksExistingReadAdmissionWithoutChangingIt() {
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            String name = "refresh_load_contract";
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            RefreshLoadReq refresh = RefreshLoadReq.builder().collectionName(name).build();
            GetLoadStateReq state = GetLoadStateReq.builder().collectionName(name).build();
            LoadCollectionReq refreshViaLoad =
                    LoadCollectionReq.builder().collectionName(name).refresh(true).build();
            client.createIndex(CreateIndexReq.builder().collectionName(name).indexParams(
                    Collections.singletonList(MultiVectorIT.denseIndex("embedding"))).build());
            assertThrows(OpenGaussMilvusException.class, () -> client.refreshLoad(refresh));
            assertThrows(OpenGaussMilvusException.class, () -> client.loadCollection(refreshViaLoad));
            assertEquals(false, client.getLoadState(state));
            assertEquals(LoadState.LoadStateNotLoad, client.getLoadStateV2(state).getState());
            client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
            client.refreshLoad(refresh);
            client.loadCollection(refreshViaLoad);
            assertTrue(client.getLoadState(state));
            GetLoadStateResp admitted = client.getLoadStateV2(state);
            assertEquals(LoadState.LoadStateLoaded, admitted.getState());
            assertNull(admitted.getProgress());
            client.releaseCollection(ReleaseCollectionReq.builder().collectionName(name).build());
            assertThrows(OpenGaussMilvusException.class, () -> client.refreshLoad(refresh));
            assertEquals(LoadState.LoadStateNotLoad, client.getLoadStateV2(state).getState());
        }
    }

    @Test
    public void describeDoesNotSilentlyIgnoreAnUnsupportedCollectionId() {
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            String name = "describe_request_identity";
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            client.describeCollection(
                                    DescribeCollectionReq.builder()
                                            .collectionName(name)
                                            .collectionId(-1L)
                                            .build()));
            assertEquals(
                    "custom_key",
                    client.describeCollection(
                                    DescribeCollectionReq.builder().collectionName(name).build())
                            .getPrimaryFieldName());
        }
    }

    @Test
    public void unsupportedDropFlagsCannotDeleteACollection() {
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            String name = "drop_request_flags";
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            client.dropCollection(
                                    DropCollectionReq.builder()
                                            .collectionName(name)
                                            .async(false)
                                            .build()));
            assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            client.dropCollection(
                                    DropCollectionReq.builder()
                                            .collectionName(name)
                                            .timeout(1L)
                                            .build()));
            assertTrue(
                    client.hasCollection(HasCollectionReq.builder().collectionName(name).build()));
        }
    }

    @Test
    public void unsupportedReleaseFlagsCannotChangeReadAvailability() {
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            String name = "release_request_flags";
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            client.createIndex(
                    CreateIndexReq.builder()
                            .collectionName(name)
                            .indexParams(
                                    Collections.singletonList(
                                            IndexParam.builder()
                                                    .fieldName("embedding")
                                                    .indexName("flat")
                                                    .indexType(IndexParam.IndexType.FLAT)
                                                    .metricType(IndexParam.MetricType.L2)
                                                    .build()))
                            .build());
            client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
            assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            client.releaseCollection(
                                    ReleaseCollectionReq.builder()
                                            .collectionName(name)
                                            .async(false)
                                            .build()));
            assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            client.releaseCollection(
                                    ReleaseCollectionReq.builder()
                                            .collectionName(name)
                                            .timeout(1L)
                                            .build()));
            assertTrue(client.getLoadState(GetLoadStateReq.builder().collectionName(name).build()));
        }
    }
}
