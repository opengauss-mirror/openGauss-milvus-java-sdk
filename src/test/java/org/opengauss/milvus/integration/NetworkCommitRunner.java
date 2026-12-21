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

import org.opengauss.milvus.TestConnections;

import com.google.gson.Gson;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.GetCollectionStatsReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.InsertReq;

import org.opengauss.milvus.JdbcConnectionConfig;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.SchemaTest;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;

/**
 * Accepts a real wire-cut harness and checks an actual committed write whose response is lost.
 *
 * @since 0.1.0
 */
public final class NetworkCommitRunner {
    private NetworkCommitRunner() {}

    /**
     * Reads transient JSON connection settings, then handshakes before the single tested commit.
     *
     * @param arguments unused
     * @throws Exception when real SQL or the harness contract fails
     */
    public static void main(String[] arguments) throws Exception {
        try (BufferedReader input =
                new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
            JsonObject settings = JsonParser.parseString(input.readLine()).getAsJsonObject();
            JdbcConnectionConfig proxied = configuration(settings, "url");
            JdbcConnectionConfig direct = configuration(settings, "directUrl");
            settings.entrySet().clear();
            verify(input, proxied, direct);
        }
    }

    private static JdbcConnectionConfig configuration(JsonObject settings, String key) {
        return JdbcConnectionConfig.builder()
                .url(settings.get(key).getAsString())
                .user(settings.get("user").getAsString())
                .password(settings.get("password").getAsString().toCharArray())
                .connectTimeoutSeconds(3)
                .queryTimeoutSeconds(3)
                .driverProperty("currentSchema", settings.get("schema").getAsString())
                .driverProperty("sslmode", "disable")
                .driverProperty("loggerLevel", "OFF")
                .build();
    }

    private static void verify(
            BufferedReader input, JdbcConnectionConfig proxied, JdbcConnectionConfig direct)
            throws Exception {
        String name = "wire_commit_" + UUID.randomUUID().toString().replace("-", "");
        Map<String, Boolean> checks = new LinkedHashMap<>();
        try (OpenGaussMilvusClient client = TestConnections.client(proxied)) {
            client.createCollection(SchemaTest.request(name, DataType.Int64, false));
            QueryIT.load(client, name);
            ReportOutput.line("ARM_NEXT_COMMIT");
            if (!"armed".equals(input.readLine())) {
                throw new IllegalStateException("Wire-cut harness did not arm");
            }
            try {
                client.insert(
                        InsertReq.builder()
                                .collectionName(name)
                                .data(
                                        Collections.singletonList(
                                                InsertIT.row(17L, "committed_once")))
                                .build());
                throw new IllegalStateException(
                        "A severed real commit acknowledgement was accepted");
            } catch (OpenGaussMilvusException failure) {
                checks.put("unknown", "unknown".equals(failure.getCommitOutcome()));
                checks.put("no_replay", !failure.isRetryable());
                checks.put(
                        "connection_error",
                        failure.getSqlState() != null && failure.getSqlState().startsWith("08"));
            }
            checks.put("client_still_open", !client.isClosed());
            checks.put("different_batch_after_recovery", Collections.singletonList(18L).equals(
                    client.insert(InsertReq.builder().collectionName(name)
                            .data(Collections.singletonList(InsertIT.row(18L, "after_recovery")))
                            .build()).getPrimaryKeys()));
        }
        verifyCommitted(direct, name, checks);
        Map<String, Object> report = new LinkedHashMap<>();
        report.put("checks", checks);
        report.put("allPassed", !checks.containsValue(false));
        ReportOutput.line(new Gson().toJson(report));
        if (checks.containsValue(false)) {
            throw new AssertionError("Real wire-cut commit contract differs");
        }
    }

    private static void verifyCommitted(
            JdbcConnectionConfig direct, String name, Map<String, Boolean> checks) {
        try (OpenGaussMilvusClient observer = TestConnections.client(direct)) {
            checks.put(
                    "committed_visible",
                    observer.get(
                                            GetReq.builder()
                                                    .collectionName(name)
                                                    .ids(Collections.singletonList(17L))
                                                    .build())
                                    .getQueryResults()
                                    .size()
                            == 1);
            checks.put(
                    "exactly_two_physical_writes",
                    observer.getCollectionStats(
                                            GetCollectionStatsReq.builder()
                                                    .collectionName(name)
                                                    .build())
                                    .getNumOfEntities()
                                    .longValue()
                            == 2L);
        }
    }
}
