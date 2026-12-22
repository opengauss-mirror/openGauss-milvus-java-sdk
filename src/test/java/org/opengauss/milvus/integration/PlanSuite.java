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

import static org.opengauss.milvus.integration.PlanFixture.Action;
import static org.opengauss.milvus.integration.PlanFixture.closeClient;
import static org.opengauss.milvus.integration.PlanFixture.equal;
import static org.opengauss.milvus.integration.PlanFixture.expected;
import static org.opengauss.milvus.integration.PlanFixture.hits;
import static org.opengauss.milvus.integration.PlanFixture.ids;
import static org.opengauss.milvus.integration.PlanFixture.reject;
import static org.opengauss.milvus.integration.PlanFixture.require;
import static org.opengauss.milvus.integration.PlanFixture.number;
import static org.opengauss.milvus.integration.PlanFixture.text;
import static org.opengauss.milvus.integration.PlanFixture.row;

import com.google.gson.Gson;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import io.milvus.v2.common.ConsistencyLevel;
import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.AddCollectionFieldReq;
import io.milvus.v2.service.collection.request.AlterCollectionFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.DescribeCollectionReq;
import io.milvus.v2.service.collection.request.DropCollectionFieldReq;
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.collection.request.GetLoadStateReq;
import io.milvus.v2.service.collection.request.HasCollectionReq;
import io.milvus.v2.service.collection.request.RefreshLoadReq;
import io.milvus.v2.service.collection.request.ReleaseCollectionReq;
import io.milvus.v2.service.collection.request.TruncateCollectionReq;
import io.milvus.v2.service.collection.response.DescribeCollectionResp;
import io.milvus.v2.service.collection.response.GetLoadStateResp;
import io.milvus.v2.service.collection.response.ListCollectionsResp;
import io.milvus.v2.service.utility.request.FlushReq;
import io.milvus.v2.service.vector.request.DeleteReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.UpsertReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.DeleteResp;
import io.milvus.v2.service.vector.response.GetResp;
import io.milvus.v2.service.vector.response.InsertResp;
import io.milvus.v2.service.vector.response.QueryResp;
import io.milvus.v2.service.vector.response.SearchResp;
import io.milvus.v2.service.vector.response.UpsertResp;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import org.opengauss.milvus.OpenGaussMilvusClient;

/**
 * Plan-numbered ordinary acceptance candidate. A PASS applies only to the named subscenario.
 *
 * @since 2026-12-03
 */
public final class PlanSuite {
    private final Properties settings;
    private int failures;
    private int executed;
    private boolean isDiscovering;
    private final Set<String> available = new LinkedHashSet<>();
    private String selection = "";

    private PlanSuite(Properties settings) {
        this.settings = settings;
    }

    /**
     * Runs selected acceptance cases using JDBC properties read from stdin.
     *
     * @param arguments optional comma-separated case prefixes
     * @throws Exception if configuration or acceptance execution fails
     */
    public static void main(String[] arguments) throws Exception {
        if (arguments.length > 1) {
            throw new IllegalArgumentException("PlanSuite [idPrefix[,idPrefix...]] < jdbc.properties");
        }
        Properties settings = new Properties();
        settings.load(System.in);
        PlanSuite suite = new PlanSuite(settings);
        if (arguments.length == 1) {
            if (arguments[0].isEmpty()) {
                throw new IllegalArgumentException("Empty case prefix");
            }
            suite.selection = arguments[0];
        }
        try {
            suite.validateSelection();
            suite.run();
            ReportOutput.line("{\"id\":\"SUMMARY\",\"executed\":"
                            + suite.executed
                            + ",\"failures\":"
                            + suite.failures
                            + "}");
        } finally {
            settings.clear();
        }
        if (suite.failures != 0) {
            throw new AssertionError(suite.failures + " subscenarios failed");
        }
    }

    private void test(String id, Action action) {
        if (isDiscovering) {
            available.add(id);
            return;
        }
        if (!selection.isEmpty() && !Arrays.stream(selection.split(",")).anyMatch(id::startsWith)) {
            return;
        }
        executed++;
        Map<String, Object> report = new LinkedHashMap<>();
        report.put("backend", "jdbc");
        report.put("id", id);
        try {
            action.run();
            report.put("status", "PASS");
        } catch (Exception | AssertionError failure) {
            failures++;
            report.put("status", "FAIL");
            // Do not expose connection exception text, which can include credentials.
            report.put("failureType", failure.getClass().getName());
            List<String> causes = new ArrayList<>();
            Throwable cause = failure;
            for (int depth = 0; cause != null && depth < 8; depth++, cause = cause.getCause()) {
                String detail = cause.getClass().getName() + ": " + String.valueOf(cause.getMessage());
                if (cause instanceof java.sql.SQLException) {
                    detail += " SQLSTATE=" + ((java.sql.SQLException) cause).getSQLState();
                }
                if (cause instanceof org.opengauss.milvus.OpenGaussMilvusException) {
                    detail += " SQLSTATE="
                                    + ((org.opengauss.milvus.OpenGaussMilvusException) cause).getSqlState();
                }
                String credentialValue = settings.getProperty("password", "");
                if (!credentialValue.isEmpty()) {
                    detail = detail.replace(credentialValue, "<redacted>");
                }
                causes.add(detail.length() > 2000 ? detail.substring(0, 2000) : detail);
            }
            report.put("causes", causes);
        }
        ReportOutput.line(new Gson().toJson(report));
    }

    private PlanFixture fixture() {
        return new PlanFixture(settings);
    }

    private void run() {
        test("L01.HNSW-default-construction", () -> ManagementCases.hnswBoundary(fixture(), false));
        test("L01.HNSW-equal-construction", () -> ManagementCases.hnswBoundary(fixture(), true));
        test("L01.reject-index-configuration", () -> ManagementCases.invalidIndexes(fixture()));
        test("C03.quick-recreate", this::quickCollection);
        test("Q04.null-filters", this::nullFilters);
        test("L04.state-refresh", this::loadState);
        test("T01.reject-blank", () -> FusionCases.textBoundary(fixture(), "blank"));
        test("T01.reject-generated-write", () -> FusionCases.textBoundary(fixture(), "write"));
        test("T01.reject-generated-projection",
                () -> FusionCases.textBoundary(fixture(), "projection"));
        test("T02.parameters-low", () -> FusionCases.textParameters(fixture(), 0, 0, true));
        test("T02.parameters-high", () -> FusionCases.textParameters(fixture(), 3, 1, true));
        test("T02.reject-k1", () -> FusionCases.textParameters(fixture(), 3.1, .75, false));
        test("T02.reject-b", () -> FusionCases.textParameters(fixture(), 1.2, -.1, false));
        test("H01.L2-default-normalization", () -> FusionCases.normalizedL2(fixture()));
        test("D02.partial-and-arrays", () -> TypedCases.partial(fixture()));
        test("S03.float32", () -> VectorCases.float32(fixture()));
        test("C05.evolution", this::fieldEvolution);
        test("D04.versions", this::versions);
        test("E01.lifecycle", this::lifecycle);
        test("L01.index-lifecycle", () -> ManagementCases.indexLifecycle(fixture()));
        test("L02.two-vectors", () -> ManagementCases.multiVector(fixture()));
        test("I01.finite", () -> IteratorCases.finite(fixture()));
        test("C04.alias", () -> ManagementCases.alias(fixture(), fixture()));
        test("C02.databases", () -> ManagementCases.databases(fixture()));
        test("L03.partitions", () -> ManagementCases.partitions(fixture()));
        runSpecializedCases();
        runReadWriteCases();
        // Remaining requirements are explicitly listed in requirements-coverage.md, never implicit
        // PASS.
    }

    private void definition() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            DescribeCollectionResp description = f.client.describeCollection(
                                    DescribeCollectionReq.builder().collectionName(f.name).build());
            require(description.getFieldNames().containsAll(Arrays.asList("id", "grp", "text", "v")),
                    "fields");
            equal(Collections.singletonList("v"),
                    description.getVectorFieldNames(),
                    "vector names");
            ids(f.rows("id > 0"), 11L, 12L, 13L, 14L);
        }
    }

    private void invalidDefinitions() throws Exception {
        try (PlanFixture f = fixture()) {
            CreateCollectionReq request = f.definition();
            request.getCollectionSchema().getFieldSchemaList().get(0).setIsPrimaryKey(false);
            reject(() -> f.client.createCollection(request));
            reject(
                    () ->
                            f.client.describeCollection(DescribeCollectionReq.builder().collectionName(f.name)
                                            .build()));
        }
        for (int defect = 0; defect < 3; defect++) {
            try (PlanFixture f = fixture()) {
                CreateCollectionReq request = f.definition();
                CreateCollectionReq.FieldSchema vector = request.getCollectionSchema().getFieldSchemaList().get(3);
                if (defect == 0) {
                    vector.setName("id");
                }
                if (defect == 1) {
                    vector.setName(String.join("", Collections.nCopies(64, "a")));
                }
                if (defect == 2) {
                    vector.setDimension(0);
                }
                reject(() -> f.client.createCollection(request));
                reject(
                        () ->
                                f.client.describeCollection(DescribeCollectionReq.builder().collectionName(f.name)
                                                .build()));
            }
        }
    }

    private void batchInsert() throws Exception {
        for (int count : new int[] {511, 512, 513}) {
            try (PlanFixture f = fixture()) {
                f.create();
                f.index(IndexParam.MetricType.L2);
                f.load();
                List<JsonObject> batch = new ArrayList<>();
                for (int i = 1; i <= count; i++) {
                    batch.add(row(i, "A", "row-" + i, 1, 0));
                }
                InsertResp response = f.insert(batch, null);
                equal((long) count, response.getInsertCnt(), "insert count");
                Set<Long> returned = new TreeSet<>();
                for (Object id : response.getPrimaryKeys()) {
                    returned.add(number(id).longValue());
                }
                Map<Long, Map<String, Object>> rows = f.rows("id > 0");
                equal(count, rows.size(), "row count");
                equal(rows.keySet(), returned, "returned keys");
                for (int i = 1; i <= count; i++) {
                    equal("row-" + i, rows.get((long) i).get("text"), "row " + i);
                }
                List<JsonObject> invalid = Arrays.asList(row(9001, "B", "first", 1, 0), row(9002, "B", "bad", 1, 0));
                invalid.get(1).add("v", JsonParser.parseString("[1]"));
                long visibleCount = f.queryCount();
                long physicalCount = f.physicalCount();
                reject(() -> f.insert(invalid, null));
                equal(visibleCount, f.queryCount(), "failed insert query count");
                equal(physicalCount, f.physicalCount(), "failed insert physical count");
                equal(rows, f.rows("id > 0"), "failed batch unchanged");
            }
        }
    }

    private void upsert() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            f.client.addCollectionField(AddCollectionFieldReq.builder().collectionName(f.name)
                    .fieldName("optional").dataType(DataType.Int64).isNullable(true).build());
            f.client.addCollectionField(AddCollectionFieldReq.builder().collectionName(f.name)
                    .fieldName("fallback").dataType(DataType.Int64).defaultValue(7L).build());
            JsonObject old = row(11, "A", "old optional", 1, 0);
            old.addProperty("optional", 99L);
            old.addProperty("fallback", 99L);
            f.client.upsert(UpsertReq.builder().collectionName(f.name).data(Collections.singletonList(old)).build());
            JsonObject replacement = row(11, "B", "replacement", 2, 2);
            UpsertResp response = f.client.upsert(UpsertReq.builder().collectionName(f.name)
                                            .data(Collections.singletonList(replacement)).build());
            equal(1L, response.getUpsertCnt(), "upsert count");
            equal(Collections.singletonList(11L), response.getPrimaryKeys(), "upsert primary keys");
            Map<Long, Map<String, Object>> before = f.query(f.observer, f.queryRequest("id > 0")
                    .outputFields(Arrays.asList("id", "grp", "text", "v", "optional", "fallback")).build());
            equal("replacement", before.get(11L).get("text"), "replaced text");
            require(before.get(11L).containsKey("optional") && before.get(11L).get("optional") == null,
                    "full replacement nullable reset");
            equal(7L, before.get(11L).get("fallback"), "full replacement default reset");
            equal("B", before.get(11L).get("grp"), "replaced group");
            equal(Arrays.asList(2F, 2F), before.get(11L).get("v"), "replaced vector");
            long visibleCount = f.queryCount();
            long physicalCount = f.physicalCount();
            List<JsonObject> bad = Arrays.asList(row(11, "A", "must rollback", 0, 0), row(99, "A", "bad", 0, 0));
            bad.get(1).add("v", JsonParser.parseString("[1]"));
            reject(
                    () ->
                            f.client.upsert(UpsertReq.builder().collectionName(f.name).data(bad).build()));
            equal(before, f.query(f.observer, f.queryRequest("id > 0")
                    .outputFields(Arrays.asList("id", "grp", "text", "v", "optional", "fallback")).build()),
                    "atomic upsert");
            equal(visibleCount, f.queryCount(), "atomic upsert query count");
            equal(physicalCount, f.physicalCount(), "atomic upsert physical count");
        }
    }

    private void delete() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            f.client.delete(DeleteReq.builder().collectionName(f.name).ids(Collections.singletonList(11L)).build());
            ids(f.rows("id > 0"), 12L, 13L, 14L);
            f.client.delete(DeleteReq.builder().collectionName(f.name).filter("grp == \"B\"").build());
            ids(f.rows("id > 0"), 12L);
            f.insert(Collections.singletonList(row(7, "A", "duplicate delete", 1, 0)), null);
            DeleteResp counted = f.client.delete(DeleteReq.builder().collectionName(f.name)
                    .ids(Arrays.asList(7L, 999L, 999L)).build());
            equal(2L, counted.getDeleteCnt(), "D03 unique requested IDs including missing");
            ids(f.rows("id > 0"), 12L);
        }
    }

    private void unsafeDelete() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            for (String filter : new String[] {"", " "}) {
                reject(
                        () ->
                                f.client.delete(DeleteReq.builder().collectionName(f.name).filter(filter).build()));
                ids(f.rows("id > 0"), 11L, 12L, 13L, 14L);
            }
            reject(
                    () ->
                            f.client.delete(DeleteReq.builder().collectionName(f.name).filter("id > 0")
                                            .ids(Collections.singletonList(11L)).build()));
            ids(f.rows("id > 0"), 11L, 12L, 13L, 14L);
        }
    }

    private void truncate() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            DescribeCollectionResp before = f.client.describeCollection(
                            DescribeCollectionReq.builder().collectionName(f.name).build());
            f.client.truncateCollection(TruncateCollectionReq.builder().collectionName(f.name).build());
            ids(f.rows("id > 0"));
            DescribeCollectionResp after = f.client.describeCollection(
                                    DescribeCollectionReq.builder().collectionName(f.name).build());
            equal(
                    before.getFieldNames(),
                    after.getFieldNames(),
                    "truncate schema");
            f.insert(Collections.singletonList(row(15, "A", "new", 1, 0)), null);
            ids(f.rows("id > 0"), 15L);
            hits(f.search(f.searchRequest().build()), new long[] {15}, new double[] {0});
        }
    }

    private void templates() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            Map<String, Object> parameters = new LinkedHashMap<>();
            parameters.put("g", "A");
            parameters.put("ids", Arrays.asList(11L, 13L));
            String filter = "grp == {g} and id in {ids}";
            ids(f.query(f.observer,
                            f.queryRequest(filter).filterTemplateValues(parameters).build()),
                    11L);
            hits(f.search(f.searchRequest().filter(filter).filterTemplateValues(parameters).build()),
                    new long[] {11},
                    new double[] {0});
            ids(f.rows("text like \"amber%\""), 11L, 13L);
            f.client.delete(DeleteReq.builder().collectionName(f.name).filter(filter).filterTemplateValues(parameters)
                            .build());
            ids(f.rows("id > 0"), 12L, 13L, 14L);
        }
    }

    private void invalidTemplates() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            for (String filter : new String[] {"grp == {g}", "id == ("}) {
                reject(() -> f.query(f.client, f.queryRequest(filter).build()));
                reject(() -> f.search(f.searchRequest().filter(filter).build()));
                reject(
                        () ->
                                f.client.delete(DeleteReq.builder().collectionName(f.name).filter(filter).build()));
                ids(f.rows("id > 0"), 11L, 12L, 13L, 14L);
            }
        }
    }

    private void pagination() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            Map<Long, Map<String, Object>> all = new TreeMap<>();
            for (int offset : new int[] {0, 2}) {
                Map<Long, Map<String, Object>> page = f.query(f.client,
                                f.queryRequest("id > 0").outputFields(Arrays.asList("id", "text")).offset(offset)
                                        .limit(2).build());
                equal(2, page.size(), "page size");
                for (Map.Entry<Long, Map<String, Object>> entry : page.entrySet()) {
                    equal(
                            new HashSet<>(Arrays.asList("id", "text")),
                            entry.getValue().keySet(),
                            "projection");
                    require(all.put(entry.getKey(), entry.getValue()) == null, "pages overlap");
                }
            }
            ids(all, 11L, 12L, 13L, 14L);
            String[] text = {"amber vector", "cobalt graph", "amber graph", "quartz index"};
            for (int i = 0; i < 4; i++) {
                equal(text[i], all.get(11L + i).get("text"), "page text");
            }
        }
    }

    private void invalidOffset() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            reject(() -> f.query(f.client, f.queryRequest("id > 0").offset(-1).build()));
            ids(f.rows("id > 0"), 11L, 12L, 13L, 14L);
        }
    }

    private void arithmetic() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            ids(f.rows("id + 1 == 14"), 13L);
            hits(f.search(f.searchRequest().filter("id + 1 == 14").build()),
                    new long[] {13},
                    new double[] {4});
            f.client.delete(DeleteReq.builder().collectionName(f.name).filter("id + 1 == 14").build());
            ids(f.rows("id > 0"), 11L, 12L, 14L);
        }
    }

    private void invalidArithmetic() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            reject(() -> f.query(f.client, f.queryRequest("text - 1 == 0").build()));
            reject(
                    () ->
                            f.client.delete(DeleteReq.builder().collectionName(f.name).filter("text - 1 == 0")
                                            .build()));
            ids(f.rows("id > 0"), 11L, 12L, 13L, 14L);
        }
    }

    private void exact(IndexParam.MetricType metric, long[] ids, double[] scores) throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(metric);
            SearchResp response = f.search(f.searchRequest().build());
            hits(response, ids, scores);
            Map<Long, Map<String, Object>> rows = f.rows("id > 0");
            for (SearchResp.SearchResult hit : response.getSearchResults().get(0)) {
                Map<String, Object> entity = hit.getEntity();
                for (String field : Arrays.asList("grp", "text")) {
                    equal(PlanFixture.expected(number(hit.getId()).longValue(), field),
                            entity.get(field),
                            "search projection");
                }
                require(!entity.containsKey("v"), "unrequested vector projection");
            }
        }
    }

    private void multiQuery() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            SearchReq valid = f.searchRequest().data(Arrays.asList(
                                            new FloatVec(Arrays.asList(1F, 0F)),
                                            new FloatVec(Arrays.asList(0F, 1F)))).build();
            SearchResp response = f.search(valid);
            equal(2, response.getSearchResults().size(), "NQ");
            equal(
                    12L,
                    number(response.getSearchResults().get(1).get(0).getId()).longValue(),
                    "second query key");
            require(Math.abs(response.getSearchResults().get(1).get(0).getScore()) <= 1e-5,
                    "second query score");
            reject(
                    () ->
                            f.search(f.searchRequest().data(Arrays.asList(
                                                            new FloatVec(Arrays.asList(1F, 0F)),
                                                            new FloatVec(Collections.singletonList(1F)))).build()));
            hits(f.search(f.searchRequest().build()),
                    new long[] {11, 12, 13, 14},
                    new double[] {0, 2, 4, 5});
        }
    }

    private void range(
            IndexParam.MetricType metric, double radius, double lower, long[] ids, double[] scores)
            throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(metric);
            Map<String, Object> parameters = new LinkedHashMap<>();
            parameters.put("radius", radius);
            parameters.put("range_filter", lower);
            hits(f.search(f.searchRequest().searchParams(parameters).build()), ids, scores);
        }
    }

    private void radius() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            hits(f.search(f.searchRequest().searchParams(Collections.singletonMap("radius", 2)).build()),
                    new long[] {11},
                    new double[] {0});
        }
    }

    private void group() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            hits(f.search(f.searchRequest().groupByFieldName("grp").groupSize(1).limit(2).build()),
                    new long[] {11, 13},
                    new double[] {0, 4});
        }
    }

    private void rangeErrors() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            reject(
                    () ->
                            f.search(f.searchRequest().searchParams(Collections.singletonMap("range_filter", 2))
                                            .build()));
            reject(() -> f.search(f.searchRequest().groupByFieldName("grp").groupSize(2).build()));
            hits(f.search(f.searchRequest().build()),
                    new long[] {11, 12, 13, 14},
                    new double[] {0, 2, 4, 5});
        }
    }

    private void reload() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            f.client.releaseCollection(ReleaseCollectionReq.builder().collectionName(f.name).build());
            f.insert(Collections.singletonList(row(15, "A", "released write", 2, 0)), null);
            f.load();
            ids(f.rows("id > 0"), 11L, 12L, 13L, 14L, 15L);
        }
    }

    private void unloaded() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            f.client.releaseCollection(ReleaseCollectionReq.builder().collectionName(f.name).build());
            reject(() -> f.rows("id == 11"));
            reject(
                    () ->
                            f.client.get(GetReq.builder().collectionName(f.name).ids(Collections.singletonList(11L))
                                            .build()));
            reject(() -> f.search(f.searchRequest().build()));
            f.load();
            ids(f.rows("id > 0"), 11L, 12L, 13L, 14L);
        }
    }

    private void flushVisibility() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            f.insert(Collections.singletonList(row(15, "A", "committed", 2, 0)), null);
            SearchReq historical = f.searchRequest().build();
            historical.setGuaranteeTimestamp(1L);
            reject(() -> f.search(historical));
            ids(f.rows("id > 0"), 11L, 12L, 13L, 14L, 15L);
            for (ConsistencyLevel consistency
                : Arrays.asList(
                            null, ConsistencyLevel.STRONG,
                            ConsistencyLevel.BOUNDED,
                            ConsistencyLevel.SESSION,
                            ConsistencyLevel.EVENTUALLY)) {
                Map<Long, Map<String, Object>> before = f.query(f.observer,
                                f.queryRequest("id == 15").consistencyLevel(consistency).build());
                ids(before, 15L);
                equal("committed", before.get(15L).get("text"), "commit visible before flush");
                f.client.flush(FlushReq.builder().collectionNames(Collections.singletonList(f.name)).build());
                equal(before,
                        f.query(f.observer,
                                f.queryRequest("id == 15").consistencyLevel(consistency).build()),
                        "flush visibility");
            }
        }
    }

    private void flushMissing() throws Exception {
        try (PlanFixture f = fixture()) {
            reject(
                    () ->
                            f.client.flush(FlushReq.builder().collectionNames(Collections.singletonList(f.name))
                                            .build()));
        }
    }

    private void backfill() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            f.client.addCollectionField(AddCollectionFieldReq.builder().collectionName(f.name).fieldName("optional")
                            .dataType(DataType.Int64).isNullable(true).build());
            f.client.addCollectionField(AddCollectionFieldReq.builder().collectionName(f.name).fieldName("rank")
                            .dataType(DataType.Int64).isNullable(true).defaultValue(0L).build());
            Map<Long, Map<String, Object>> rows = f.query(f.observer,
                            f.queryRequest("id > 0").outputFields(Arrays.asList("id", "optional", "rank")).build());
            ids(rows, 11L, 12L, 13L, 14L);
            for (Map<String, Object> row : rows.values()) {
                require(row.containsKey("optional") && row.get("optional") == null,
                        "nullable backfill");
                equal(0L, number(row.get("rank")).longValue(), "default backfill");
            }
        }
    }

    private void async() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            GetReq get = GetReq.builder().collectionName(f.name).ids(Collections.singletonList(11L))
                            .outputFields(Arrays.asList("id", "grp", "text")).build();
            QueryReq query = f.queryRequest("id > 0").build();
            SearchReq search = f.searchRequest().build();
            Gson gson = new Gson();
            equal(gson.toJsonTree(f.client.get(get)),
                    gson.toJsonTree(f.client.getAsync(get).get(30, TimeUnit.SECONDS)),
                    "get Future");
            equal(gson.toJsonTree(f.client.query(query)),
                    gson.toJsonTree(f.client.queryAsync(query).get(30, TimeUnit.SECONDS)),
                    "query Future");
            equal(gson.toJsonTree(f.client.search(search)),
                    gson.toJsonTree(f.client.searchAsync(search).get(30, TimeUnit.SECONDS)),
                    "search Future");
            SearchReq bad = f.searchRequest().data(Collections.singletonList(
                                            new FloatVec(Collections.singletonList(1F)))).build();
            CompletableFuture<SearchResp> future = f.client.searchAsync(bad);
            try {
                future.get(30, TimeUnit.SECONDS);
                throw new AssertionError("async invalid dimension accepted");
            } catch (ExecutionException expected) {
                require(expected.getCause() != null, "future cause");
            }
            ids(f.rows("id > 0"), 11L, 12L, 13L, 14L);
        }
    }

    private void lifecycle() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            hits(f.search(f.searchRequest().build()),
                    new long[] {11, 12, 13, 14},
                    new double[] {0, 2, 4, 5});
            Map<String, Object> parameters = new LinkedHashMap<>();
            parameters.put("g", "A");
            parameters.put("ids", Arrays.asList(11L, 13L));
            ids(f.query(f.client,
                            f.queryRequest("grp == {g} and id in {ids}").filterTemplateValues(parameters).build()),
                    11L);
            f.client.upsert(UpsertReq.builder().collectionName(f.name)
                            .data(Collections.singletonList(row(11, "A", "saffron vector", 1, 1))).build());
            f.client.delete(DeleteReq.builder().collectionName(f.name).partitionName("p1")
                            .ids(Collections.singletonList(13L)).build());
            Map<Long, Map<String, Object>> before = f.rows("id > 0");
            ids(before, 11L, 12L, 14L);
            equal("saffron vector", before.get(11L).get("text"), "lifecycle updated text");
            equal(Arrays.asList(1F, 1F), before.get(11L).get("v"), "lifecycle updated vector");
            closeClient(f.client);
            OpenGaussMilvusClient fresh = PlanFixture.connect(settings);
            try {
                equal(before, f.query(fresh, f.queryRequest("id > 0").build()), "reconnected rows");
                hits(fresh.search(f.searchRequest().build()),
                        new long[] {11, 12, 14},
                        new double[] {1, 2, 5});
            } finally {
                closeClient(fresh);
            }
        }
    }

    private void fieldEvolution() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            f.client.addCollectionField(AddCollectionFieldReq.builder().collectionName(f.name).fieldName("optional")
                            .dataType(DataType.Int64).isNullable(true).build());
            f.client.addCollectionField(AddCollectionFieldReq.builder().collectionName(f.name).fieldName("rank")
                            .dataType(DataType.Int64).defaultValue(0L).build());
            f.client.alterCollectionField(AlterCollectionFieldReq.builder().collectionName(f.name).fieldName("text")
                            .property("max_length", "128").build());
            String longText = String.join("", Collections.nCopies(80, "x"));
            f.insert(Collections.singletonList(row(15, "A", longText, 1, 0)), null);
            equal(longText, f.rows("id == 15").get(15L).get("text"), "widened text roundtrip");
            Map<Long, Map<String, Object>> before = f.rows("id > 0");
            for (String protectedField : Arrays.asList("id", "v")) {
                reject(
                        () ->
                                f.client.dropCollectionField(DropCollectionFieldReq.builder().collectionName(f.name)
                                                .fieldName(protectedField).build()));
                equal(before, f.rows("id > 0"), "protected drop unchanged");
            }
            DescribeCollectionReq describe = DescribeCollectionReq.builder().collectionName(f.name).build();
            JsonElement schema = new Gson().toJsonTree(f.observer.describeCollection(describe));
            reject(
                    () ->
                            f.client.alterCollectionField(AlterCollectionFieldReq.builder().collectionName(f.name)
                                            .fieldName("text").property("max_length", "32").build()));
            equal(schema,
                    new Gson().toJsonTree(f.observer.describeCollection(describe)),
                    "failed shrink schema");
            reject(
                    () ->
                            f.client.addCollectionField(AddCollectionFieldReq.builder().collectionName(f.name)
                                            .fieldName("required").dataType(DataType.Int64).build()));
            equal(schema,
                    new Gson().toJsonTree(f.observer.describeCollection(describe)),
                    "failed add required schema");
            equal(before, f.rows("id > 0"), "failed DDL data unchanged");
            for (String field : Arrays.asList("optional", "rank")) {
                f.client.dropCollectionField(DropCollectionFieldReq.builder().collectionName(f.name).fieldName(field)
                                .build());
            }
            DescribeCollectionResp after = f.observer.describeCollection(describe);
            require(
                    !after.getFieldNames().contains("optional")
                            && !after.getFieldNames().contains("rank"),
                    "ordinary fields removed");
            equal(before, f.rows("id > 0"), "drop ordinary preserves other data");
        }
    }

    private void versions() throws Exception {
        try (PlanFixture f = fixture()) {
            f.create();
            f.index(IndexParam.MetricType.L2);
            f.load();
            f.insert(Collections.singletonList(row(11, "A", "old", 1, 0)), null);
            f.insert(Collections.singletonList(row(11, "A", "new", 1, 0)), null);
            f.insert(Collections.singletonList(row(12, "A", "other", 0, 1)), null);
            GetResp get = f.client.get(GetReq.builder().collectionName(f.name).ids(Collections.singletonList(11L))
                                            .outputFields(Collections.singletonList("text")).build());
            equal("new", get.getQueryResults().get(0).getEntity().get("text"), "get latest");
            Map<Long, Map<String, Object>> matching = f.rows("text == \"old\"");
            ids(matching, 11L);
            equal("old", matching.get(11L).get("text"), "latest matching version");
            ids(f.rows("text == \"new\""), 11L);
            ids(f.rows("id > 0"), 11L, 12L);
            QueryReq count = f.queryRequest("id > 0").outputFields(Collections.singletonList("count(*)")).limit(0)
                            .offset(0).build();
            QueryResp physical = f.observer.query(count);
            equal(
                    3L,
                    number(physical.getQueryResults().get(0).getEntity().get("count(*)")).longValue(),
                    "query count before delete");
            equal(3L, f.physicalCount(), "physical stats before delete");
            reject(
                    () ->
                            f.client.query(f.queryRequest("id > 0").outputFields(Arrays.asList("count(*)", "text"))
                                            .limit(0).offset(0).build()));
            equal(3L, f.queryCount(), "mixed projection rejection preserves query count");
            f.client.delete(DeleteReq.builder().collectionName(f.name).filter("text == \"old\"").build());
            ids(f.rows("id > 0"), 12L);
            GetResp absent = f.client.get(GetReq.builder().collectionName(f.name).ids(Collections.singletonList(11L))
                                            .build());
            require(absent.getQueryResults().isEmpty(), "all key versions deleted");
            hits(f.search(f.searchRequest().filter("id == 11").build()),
                    new long[] {},
                    new double[] {});
            physical = f.observer.query(count);
            equal(
                    1L,
                    number(physical.getQueryResults().get(0).getEntity().get("count(*)")).longValue(),
                    "query count after delete");
            equal(3L, f.physicalCount(), "physical stats after delete");
        }
    }

    private void nullFilters() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            f.client.addCollectionField(AddCollectionFieldReq.builder().collectionName(f.name).fieldName("optional")
                            .dataType(DataType.Int64).isNullable(true).build());
            JsonObject patch = new JsonObject();
            patch.addProperty("id", 11);
            patch.addProperty("optional", 5);
            f.client.upsert(UpsertReq.builder().collectionName(f.name).partialUpdate(true)
                            .data(Collections.singletonList(patch)).build());
            ids(f.rows("optional IS NULL"), 12L, 13L, 14L);
            ids(f.rows("optional IS NOT NULL"), 11L);
        }
    }

    private void loadState() throws Exception {
        try (PlanFixture f = fixture()) {
            f.prepare(IndexParam.MetricType.L2);
            GetLoadStateReq request = GetLoadStateReq.builder().collectionName(f.name).build();
            String stateMethod = "getLoadStateV2";
            GetLoadStateResp loaded = f.client.getLoadStateV2(request);
            equal(io.milvus.grpc.LoadState.LoadStateLoaded, loaded.getState(), "loaded state");
            f.client.refreshLoad(RefreshLoadReq.builder().collectionName(f.name).build());
            f.client.releaseCollection(ReleaseCollectionReq.builder().collectionName(f.name).build());
            reject(
                    () ->
                            f.client.refreshLoad(RefreshLoadReq.builder().collectionName(f.name).build()));
            GetLoadStateResp released = f.client.getLoadStateV2(request);
            equal(io.milvus.grpc.LoadState.LoadStateNotLoad,
                    released.getState(),
                    "released state preserved");
            reject(() -> f.rows("id > 0"));
        }
    }

    private void quickCollection() throws Exception {
        try (PlanFixture f = fixture()) {
            f.client.createCollection(CreateCollectionReq.builder().collectionName(f.name).dimension(2)
                            .primaryFieldName("id").vectorFieldName("v").autoID(false).enableDynamicField(true)
                            .build());
            f.isCreated = true;
            equal(true,
                    f.client.hasCollection(HasCollectionReq.builder().collectionName(f.name).build()),
                    "quick exists");
            ListCollectionsResp listed = f.client.listCollections();
            require(listed.getCollectionNames().contains(f.name), "quick listed");
            DescribeCollectionResp description = f.client.describeCollection(
                                    DescribeCollectionReq.builder().collectionName(f.name).build());
            equal("id", description.getPrimaryFieldName(), "quick primary");
            List<?> indexes = f.client.listIndexes(io.milvus.v2.service.index.request.ListIndexesReq.builder()
                                            .collectionName(f.name).build());
            equal(1, indexes.size(), "quick index count");
            io.milvus.v2.service.index.response.DescribeIndexResp index = f.client.describeIndex(
                                    io.milvus.v2.service.index.request.DescribeIndexReq.builder().collectionName(f.name)
                                            .indexName(String.valueOf(indexes.get(0))).build());
            equal(IndexParam.IndexType.AUTOINDEX,
                    index.getIndexDescriptions().get(0).getIndexType(),
                    "quick logical AUTOINDEX");
            equal("ANN",
                    index.getIndexDescriptions().get(0).getProperties().get("adapter_execution"),
                    "quick physical vector index mapping");
            f.insert(Collections.singletonList(row(11, "A", "old quick", 1, 0)), null);
            ids(f.rows("id > 0"), 11L);
            f.client.dropCollection(DropCollectionReq.builder().collectionName(f.name).build());
            f.isCreated = false;
            equal(false,
                    f.client.hasCollection(HasCollectionReq.builder().collectionName(f.name).build()),
                    "dropped missing");
            f.create();
            f.insert(Collections.singletonList(row(15, "B", "new explicit", 0, 1)), null);
            f.index(IndexParam.MetricType.L2);
            f.load();
            ids(f.rows("id > 0"), 15L);
            equal("new explicit", f.rows("id == 15").get(15L).get("text"), "rebuilt only new data");
        }
    }

    private void validateSelection() {
        isDiscovering = true;
        run();
        isDiscovering = false;
        if (!selection.isEmpty()) {
            for (String prefix : selection.split(",", -1)) {
                if (prefix.isEmpty() || available.stream().noneMatch(id -> id.startsWith(prefix))) {
                    throw new IllegalArgumentException("Unknown or empty case prefix: " + prefix);
                }
            }
        }
    }

    private void runReadWriteCases() {
        test("S01.int64", () -> TypedCases.primaryKeys(fixture(), DataType.Int64, false));
        test("S01.varchar", () -> TypedCases.primaryKeys(fixture(), DataType.VarChar, false));
        test("S01.auto", () -> TypedCases.primaryKeys(fixture(), DataType.Int64, true));
        test("S01-S02.scalar-default-null-boundaries", () -> TypedCases.scalars(fixture()));
        test("S04-Q02.structured", () -> TypedCases.structured(fixture()));
        test("C03.explicit-definition", this::definition);
        test("C03.invalid-definitions", this::invalidDefinitions);
        test("D01.boundaries-and-atomicity", this::batchInsert);
        test("D02.full-update-and-atomicity", this::upsert);
        test("D03.id-and-filter-delete", this::delete);
        test("D03.reject-unsafe-delete", this::unsafeDelete);
        test("D03.truncate", this::truncate);
        test("Q01.templates", this::templates);
        test("Q01.invalid-templates", this::invalidTemplates);
        test("Q02.projection-pagination", this::pagination);
        test("Q02.invalid-offset", this::invalidOffset);
        test("Q04.arithmetic", this::arithmetic);
        test("Q04.invalid-arithmetic", this::invalidArithmetic);
        runVectorAndLifecycleCases();
    }

    private void runSpecializedCases() {
        test("H01-R02.hybrid", () -> FusionCases.hybrid(fixture()));
        test("T01-T03-SP02.text", () -> FusionCases.text(fixture()));
        test("S03.fp16", () -> VectorCases.lowPrecision(fixture(), DataType.Float16Vector));
        test("S03.bf16", () -> VectorCases.lowPrecision(fixture(), DataType.BFloat16Vector));
        test("V03.hamming", () -> VectorCases.binary(fixture(), IndexParam.MetricType.HAMMING));
        test("V03.jaccard", () -> VectorCases.binary(fixture(), IndexParam.MetricType.JACCARD));
        test("V04.inverted",
            () -> VectorCases.sparse(fixture(), IndexParam.IndexType.SPARSE_INVERTED_INDEX));
        test("V04.wand", () -> VectorCases.sparse(fixture(), IndexParam.IndexType.SPARSE_WAND));
        test("V06.duplicate-window", () -> VectorCases.duplicateWindow(fixture()));
        test("V07.windows", () -> VectorCases.windows(fixture()));
    }

    private void runVectorAndLifecycleCases() {
        test("V01.L2",
        () ->
                exact(IndexParam.MetricType.L2,
                        new long[] {11, 12, 13, 14},
                        new double[] {0, 2, 4, 5}));
        test("V01.IP",
        () ->
                exact(IndexParam.MetricType.IP,
                        new long[] {14, 11, 12, 13},
                        new double[] {3, 1, 0, -1}));
        test("V01.COSINE",
        () ->
                exact(IndexParam.MetricType.COSINE,
                        new long[] {11, 14, 12, 13},
                        new double[] {1, 3 / Math.sqrt(10), 0, -1}));
        test("V01.multi-query-atomicity", this::multiQuery);
        test("V02.L2-range",
        () ->
                range(IndexParam.MetricType.L2,
                        5,
                        2,
                        new long[] {12, 13},
                        new double[] {2, 4}));
        test("V02.IP-range",
        () ->
                range(IndexParam.MetricType.IP,
                        0,
                        3,
                        new long[] {14, 11},
                        new double[] {3, 1}));
        test("V02.radius-only", this::radius);
        test("V02.group", this::group);
        test("V02.unsupported-range-group", this::rangeErrors);
        test("L04.release-write-reload", this::reload);
        test("L04.unloaded-reads", this::unloaded);
        test("Q03.flush-visibility", this::flushVisibility);
        test("Q03.flush-missing", this::flushMissing);
        test("C05.nullable-default-backfill", this::backfill);
        test("R02.get-query-search", this::async);
    }
}
