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
import com.google.gson.GsonBuilder;
import com.google.gson.JsonObject;

import io.milvus.v2.client.ConnectConfig;
import io.milvus.v2.client.MilvusClientV2;
import io.milvus.v2.client.RetryConfig;
import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.DescribeCollectionReq;
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.collection.response.DescribeCollectionResp;
import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.response.GetResp;
import io.milvus.v2.service.vector.response.InsertResp;
import io.milvus.v2.service.vector.response.SearchResp;

import org.opengauss.milvus.JdbcConnectionConfig;
import org.opengauss.milvus.schema.SchemaTest;

import java.lang.reflect.InvocationTargetException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.UUID;

/**
 * Runs identical official requests against native Milvus or the actual JDBC adapter.
 *
 * @since 0.1.0
 */
public final class DifferentialRunner {
    private static final Gson JSON = new GsonBuilder().serializeNulls().create();
    private static final Map<String, Object> REPORT = new LinkedHashMap<>();
    private static final Map<String, Boolean> CHECKS = new LinkedHashMap<>();

    private final Object client;
    private final List<String> collections = new ArrayList<>();

    private DifferentialRunner(Object client) {
        this.client = client;
    }

    /**
     * Reads connection settings from standard input and emits a credential-free JSON observation.
     *
     * @param arguments one backend mode: native or jdbc
     * @throws ReflectiveOperationException if the underlying operation cannot complete
     * @throws IOException if the underlying operation cannot complete
     */
    public static void main(String[] arguments)
            throws ReflectiveOperationException, java.io.IOException {
        Properties settings = new Properties();
        settings.load(System.in);
        Object client = connect(arguments[0], settings);
        REPORT.put("mode", arguments[0]);
        REPORT.put("java", System.getProperty("java.version"));
        REPORT.put("clientClass", client.getClass().getName());
        REPORT.put(
                "clientOrigin",
                client.getClass().getProtectionDomain().getCodeSource().getLocation().toString());
        REPORT.put(
                "dtoOrigin",
                SearchReq.class.getProtectionDomain().getCodeSource().getLocation().toString());
        DifferentialRunner runner = new DifferentialRunner(client);
        boolean isComplete = false;
        try {
            REPORT.put("serverVersion", runner.call("getServerVersion"));
            List<IndexParam.MetricType> metrics =
                    Arrays.asList(
                            IndexParam.MetricType.L2,
                            IndexParam.MetricType.IP,
                            IndexParam.MetricType.COSINE);
            for (IndexParam.MetricType metric : metrics) {
                runner.metric(metric);
            }
            runner.stringKey();
            isComplete = true;
        } catch (ReflectiveOperationException failure) {
            REPORT.put("fatal", failure.getClass().getName() + ": " + failure.getMessage());
            throw failure;
        } finally {
            runner.cleanup();
            settings.clear();
            REPORT.put("checks", CHECKS);
            REPORT.put(
                    "allPassed",
                    isComplete && !REPORT.containsKey("fatal") && !CHECKS.containsValue(false));
            ReportOutput.line(JSON.toJson(REPORT));
        }
        if (CHECKS.containsValue(false)) {
            throw new AssertionError("Backend contract differs; retain the JSON observations");
        }
    }

    private static Object connect(String mode, Properties settings) {
        if ("native".equals(mode)) {
            MilvusClientV2 client =
                    new MilvusClientV2(
                            ConnectConfig.builder()
                                    .uri(settings.getProperty("uri"))
                                    .rpcDeadlineMs(15000)
                                    .build());
            client.retryConfig(RetryConfig.builder().maxRetryTimes(1).build());
            return client;
        }
        if (!"jdbc".equals(mode)) {
            throw new IllegalArgumentException("Use native or jdbc mode");
        }
        return TestConnections.client(
                JdbcConnectionConfig.builder()
                        .url(settings.getProperty("url"))
                        .user(settings.getProperty("user"))
                        .password(settings.getProperty("password").toCharArray())
                        .driverProperty("currentSchema", settings.getProperty("schema"))
                        .build());
    }

    private Object call(String method, Object request) throws ReflectiveOperationException {
        try {
            return ContractSupport.invokeRaw(client, method, request);
        } catch (InvocationTargetException failure) {
            throw new InvocationTargetException(
                    failure.getTargetException(), "Backend operation failed: " + method);
        }
    }

    private Object call(String method) throws ReflectiveOperationException {
        try {
            return client.getClass().getMethod(method).invoke(client);
        } catch (InvocationTargetException failure) {
            throw new InvocationTargetException(
                    failure.getTargetException(), "Backend operation failed: " + method);
        }
    }

    private io.milvus.v2.service.collection.request.CreateCollectionReq schema(
            String name, DataType type) {
        io.milvus.v2.service.collection.request.CreateCollectionReq request =
                SchemaTest.request(name, type, false);
        request.setConsistencyLevel(io.milvus.v2.common.ConsistencyLevel.STRONG);
        return request;
    }

    private String createName(String suffix) {
        String name =
                "java_contract_" + suffix + "_" + UUID.randomUUID().toString().replace("-", "");
        collections.add(name);
        return name;
    }

    private void metric(IndexParam.MetricType metric) throws ReflectiveOperationException {
        String name = createName(metric.name().toLowerCase(java.util.Locale.ROOT));
        prepare(name, DataType.Int64, metric);
        DescribeCollectionResp description =
                DescribeCollectionResp.class.cast(
                        call(
                                "describeCollection",
                                DescribeCollectionReq.builder().collectionName(name).build()));
        check(metric + "_describe_primary", "custom_key".equals(description.getPrimaryFieldName()));
        InsertResp inserted =
                InsertResp.class.cast(
                        call(
                                "insert",
                                InsertReq.builder()
                                        .collectionName(name)
                                        .data(
                                                SearchIT.exactRows("中文 ' ;"))
                                        .build()));
        check(
                metric + "_insert",
                inserted.getInsertCnt() == 3
                        && inserted.getPrimaryKeys().equals(Arrays.<Object>asList(1L, 2L, 3L)));
        GetResp found =
                GetResp.class.cast(
                        call(
                                "get",
                                GetReq.builder()
                                        .collectionName(name)
                                        .ids(Arrays.<Object>asList(1L, 3L))
                                        .outputFields(
                                                Arrays.asList("custom_key", "title", "embedding"))
                                        .build()));
        check(metric + "_get", found.getQueryResults().size() == 2);
        REPORT.put(metric + "_get", found);
        SearchResp searched = SearchResp.class.cast(call("search", search(name, metric)));
        REPORT.put(metric + "_search", searched);
        SearchIT.verifyMetric(metric, searched.getSearchResults().get(0), false)
                .forEach((key, passed) -> check(metric + "_" + key, passed));
        GetResp empty =
                GetResp.class.cast(
                        call(
                                "get",
                                GetReq.builder()
                                        .collectionName(name)
                                        .ids(Collections.emptyList())
                                        .build()));
        check(metric + "_empty_get", empty.getQueryResults().isEmpty());
    }

    private void prepare(String name, DataType primary, IndexParam.MetricType metric)
            throws ReflectiveOperationException {
        call("createCollection", schema(name, primary));
        call(
                "createIndex",
                CreateIndexReq.builder()
                        .collectionName(name)
                        .indexParams(
                                Collections.singletonList(
                                        IndexParam.builder()
                                                .fieldName("embedding")
                                                .indexType(IndexParam.IndexType.FLAT)
                                                .metricType(metric)
                                                .build()))
                        .build());
        call("loadCollection", LoadCollectionReq.builder().collectionName(name).build());
    }

    private SearchReq search(String name, IndexParam.MetricType metric) {
        return SearchIT.exactSearch(name, metric, true);
    }

    private void stringKey() throws ReflectiveOperationException {
        String name = createName("string");
        call("createCollection", schema(name, DataType.VarChar));
        call(
                "createIndex",
                CreateIndexReq.builder()
                        .collectionName(name)
                        .indexParams(
                                Collections.singletonList(
                                        IndexParam.builder()
                                                .fieldName("embedding")
                                                .indexType(IndexParam.IndexType.FLAT)
                                                .metricType(IndexParam.MetricType.L2)
                                                .build()))
                        .build());
        call("loadCollection", LoadCollectionReq.builder().collectionName(name).build());
        JsonObject entity = SearchIT.row(0, "string", "[1,2]");
        String key = "key'\\; SELECT 999 --";
        entity.addProperty("custom_key", key);
        call(
                "insert",
                InsertReq.builder()
                        .collectionName(name)
                        .data(Collections.singletonList(entity))
                        .build());
        GetResp found =
                GetResp.class.cast(
                        call(
                                "get",
                                GetReq.builder()
                                        .collectionName(name)
                                        .ids(Collections.<Object>singletonList(key))
                                        .build()));
        REPORT.put("string_get", found);
        check(
                "string_id_preserved",
                found.getQueryResults().size() == 1
                        && key.equals(
                                found.getQueryResults().get(0).getEntity().get("custom_key")));
    }

    private void cleanup() {
        for (String name : collections) {
            try {
                call("dropCollection", DropCollectionReq.builder().collectionName(name).build());
            } catch (ReflectiveOperationException failure) {
                check("drop_cleanup_" + name, false);
            }
        }
        try {
            call("close");
            call("close");
            check("repeat_close", true);
        } catch (ReflectiveOperationException failure) {
            check("repeat_close", false);
        }
        boolean isRejected = false;
        try {
            call("getServerVersion");
        } catch (ReflectiveOperationException expected) {
            isRejected = true;
        }
        check("after_close_rejected", isRejected);
    }

    private static void check(String name, boolean isPassed) {
        CHECKS.put(name, isPassed);
    }
}
