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

package org.opengauss.milvus.example;

import com.google.gson.JsonObject;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.GetResp;
import io.milvus.v2.service.vector.response.InsertResp;
import io.milvus.v2.service.vector.response.SearchResp;

import org.opengauss.milvus.JdbcConnectionConfig;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;

import java.util.Arrays;
import java.util.Collections;

/**
 * Quickstart covering connection lifecycle, optional SSL verify-full, basic CRUD/search,
 * and sanitized error diagnostics.
 *
 * @since 0.1.0
 */
public final class ExampleBasic {
    private ExampleBasic() {
    }

    /**
     * Runs connection, optional SSL verify-full, basic vector search, and diagnostic inspection.
     *
     * @param arguments unused command-line arguments
     */
    public static void main(String[] arguments) {
        verifyConnectionLifecycle();
        verifyOptionalTls();
        String name = ExampleSupport.name("basic");
        try (ExampleSupport.Fixture fixture = ExampleSupport.fixture(
                name, ExampleSupport.collection(name, DataType.Int64, false, IndexParam.MetricType.L2))) {
            verifyQuickstartSearch(fixture.client, name);
            verifyDiagnostics(fixture.client, name);
        }
    }

    private static void verifyConnectionLifecycle() {
        OpenGaussMilvusClient client = ExampleSupport.client();
        try {
            ExampleSupport.require(!client.getServerVersion().isEmpty(), "Server version expected");
        } finally {
            client.close();
            client.close();
        }
        ExampleSupport.require(client.isClosed(), "Repeated close remains idempotent");
        ExampleSupport.output("Connection lifecycle and idempotent close: OK");
    }

    private static void verifyOptionalTls() {
        String rootCert = System.getenv("OPENGAUSS_SSL_ROOT_CERT");
        if (rootCert == null || rootCert.isEmpty()) {
            return;
        }
        JdbcConnectionConfig config = ExampleSupport.configBuilder()
                .connectTimeoutSeconds(5)
                .queryTimeoutSeconds(5)
                .driverProperty("sslmode", "verify-full")
                .driverProperty("sslrootcert", rootCert)
                .driverProperty("sslcert", "")
                .driverProperty("sslkey", "")
                .build();
        try (OpenGaussMilvusClient sslClient = new OpenGaussMilvusClient(config)) {
            ExampleSupport.require(!sslClient.getServerVersion().isEmpty(), "SSL metadata expected");
        }
        ExampleSupport.output("Verified SSL verify-full connection: OK");
    }

    private static void verifyQuickstartSearch(OpenGaussMilvusClient client, String name) {
        long key = 9007199254740993L;
        JsonObject row = ExampleSupport.row(key, "sample", "[3,4]");
        InsertResp inserted = client.insert(InsertReq.builder()
                .collectionName(name).data(Collections.singletonList(row)).build());
        ExampleSupport.require(
                inserted.getInsertCnt() == 1 && inserted.getPrimaryKeys().equals(Collections.singletonList(key)),
                "Insert must preserve the large Int64 key");
        GetResp read = client.get(GetReq.builder()
                .collectionName(name).ids(Collections.<Object>singletonList(key)).build());
        ExampleSupport.require(
                read.getQueryResults().size() == 1
                        && read.getQueryResults().get(0).getEntity().get("id").equals(key),
                "Read must preserve the original key");
        SearchResp found = client.search(SearchReq.builder()
                .collectionName(name)
                .data(Collections.singletonList(new FloatVec(new float[] {0, 0})))
                .limit(1)
                .outputFields(Arrays.asList("id", "title"))
                .build());
        ExampleSupport.require(
                found.getSearchResults().get(0).get(0).getScore() == 25.0F,
                "L2 must return squared distance 25");
        ExampleSupport.output("Basic quickstart: insert=1, read=1, L2=25.0, key=" + key);
    }

    private static void verifyDiagnostics(OpenGaussMilvusClient client, String name) {
        try {
            client.insert(InsertReq.builder().collectionName(name)
                    .data(Collections.singletonList(ExampleSupport.row(1L, "bad", "[0]"))).build());
            throw new IllegalStateException("Invalid vector dimension must be rejected");
        } catch (OpenGaussMilvusException failure) {
            ExampleSupport.require(!failure.isRetryable(), "Automatic replay is disabled");
            ExampleSupport.output("Diagnostic: code=" + failure.getErrorCode()
                    + ", state=" + failure.getSqlState()
                    + ", outcome=" + failure.getCommitOutcome());
        }
    }
}
