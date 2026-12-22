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

import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.BaseVector;
import io.milvus.v2.service.vector.response.SearchResp;

import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.index.IndexDefinition;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.ReadRequestChecks;

import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Vector searches with per-query candidate windows and one statement snapshot for the batch.
 *
 * @since 0.1.0
 */
public final class SearchExecutor {
    private static final String ORDER = " ORDER BY \"__query\",\"__distance\",\"_og_row_id\" DESC";

    private final JdbcSession session;
    private final PersistentCatalog catalog;

    /**
     * Binds search work to the client's owned JDBC session.
     *
     * @param session the owned serialized JDBC session
     */
    public SearchExecutor(JdbcSession session) {
        this.session = session;
        catalog = new PersistentCatalog(session);
    }

    /**
     * Preserves query positions and constructs all official response objects before returning.
     *
     * @param request the official request and its explicitly supported options
     * @return the official response preserving input query groups
     */
    public SearchResp search(SearchReq request) {
        validate(request);
        return session.runBounded(sql -> execute(sql, request));
    }

    private SearchResp execute(SqlContext sql, SearchReq request) throws SQLException {
        SearchPlan plan = prepare(sql, request);
        IndexDefinition index = plan.index;
        configure(sql, plan.options);
        if (index.isBm25()) {
            new org.opengauss.milvus.function.Bm25Catalog(catalog).configure(sql, index);
        }
        List<String> vectors = encode(request, plan);
        if (vectors.size() > 128) {
            return SearchResp.builder().searchResults(readLargeBatch(sql, vectors, plan, request)).build();
        }
        return SearchResp.builder()
                .searchResults(read(sql, vectors, plan, request))
                .build();
    }

    private SearchPlan prepare(SqlContext sql, SearchReq request) throws SQLException {
        CollectionDefinition collection = catalog.requireForRead(sql, request.getCollectionName());
        org.opengauss.milvus.partition.PartitionScope scope =
                org.opengauss.milvus.partition.PartitionScope.reads(
                        sql, catalog, collection, request.getPartitionNames());
        IndexDefinition index = requireIndex(sql, collection, request);
        org.opengauss.milvus.expression.SqlFilter filter =
                org.opengauss.milvus.expression.FilterCompiler.compile(
                        collection, request.getFilter(), request.getFilterTemplateValues());
        if (index.isBm25()) {
            validateTextOptions(request);
        }
        return new SearchPlan(collection, index, request, filter, scope);
    }

    private static void validateTextOptions(SearchReq request) {
        Checks.require(
                request.getSearchParams() == null || request.getSearchParams().isEmpty(),
                "BM25 does not support vector query parameters");
        Checks.require(
                request.getGroupByFieldName() == null || request.getGroupByFieldName().isEmpty(),
                "BM25 grouping is not supported");
        Checks.require(
                request.getGroupSize() == null && request.getStrictGroupSize() == null,
                "BM25 group options are not supported");
    }

    private static List<String> encodeTexts(SearchReq request) {
        List<String> texts = new ArrayList<>();
        for (BaseVector vector : request.getData()) {
            Checks.require(
                    vector instanceof io.milvus.v2.service.vector.request.data.EmbeddedText,
                    "BM25 requires official EmbeddedText queries");
            String text = String.class.cast(vector.getData());
            Checks.require(
                    text != null
                            && !text.trim().isEmpty()
                            && text.indexOf('\0') < 0
                            && java.nio.charset.StandardCharsets.UTF_8.newEncoder().canEncode(text)
                            && text.getBytes(java.nio.charset.StandardCharsets.UTF_8).length
                                    <= 65535,
                    "BM25 text requires nonempty valid UTF8 without NUL, up to 65535 bytes");
            texts.add(text);
        }
        return texts;
    }

    private void configure(SqlContext sql, SearchOptions options) throws SQLException {
        for (java.util.Map.Entry<String, Integer> setting : options.settings().entrySet()) {
            sql.query(
                    "SELECT pg_catalog.set_config(?,?,true)",
                    rows -> Boolean.TRUE,
                    Arrays.asList(setting.getKey(), setting.getValue().toString()));
        }
    }

    private IndexDefinition requireIndex(
            SqlContext sql, CollectionDefinition collection, SearchReq request)
            throws SQLException {
        String annsField = normalizeAnnsField(request.getAnnsField());
        Checks.require(
                !collection.hasMultipleVectors() || !annsField.isEmpty(),
                "Multiple vector fields require an explicit annsField");
        java.util.Optional<IndexDefinition> registered =
                org.opengauss.milvus.index.IndexSet.decode(
                                catalog.indexes(sql, collection.getName()), collection)
                        .select(annsField, null);
        Checks.require(registered.isPresent(), "Create a supported vector index before searching");
        IndexDefinition index = registered.get();
        Checks.require(
                annsField.isEmpty() || annsField.equals(index.getFieldName()),
                "Unknown indexed vector field");
        Checks.require(
                request.getMetricType() == null || request.getMetricType() == index.getMetric(),
                "Search metric conflicts with the index");
        new org.opengauss.milvus.index.PhysicalIndex(catalog).verify(sql, collection, index);
        return index;
    }

    private static String normalizeAnnsField(String field) {
        return field == null || field.trim().isEmpty() ? "" : field;
    }

    private void validate(SearchReq request) {
        Checks.database(request.getDatabaseName());
        ReadRequestChecks.check(request);
        Checks.require(
                request.getData() != null
                        && !request.getData().isEmpty()
                        && request.getData().size() <= 16384,
                "Search requires 1..16384 matching vector queries");
        Checks.require(
                request.getLimit() > 0
                        && request.getLimit() <= 16384
                        && request.getOffset() >= 0
                        && request.getOffset() <= 16384 - request.getLimit(),
                "Search window requires 1..16384 candidates");
    }

    private List<String> encode(SearchReq request, SearchPlan plan) {
        if (plan.index.isBm25()) {
            Checks.require(request.getData().size() <= 128, "BM25 requires 1..128 text queries");
            return encodeTexts(request);
        }
        List<String> result = new ArrayList<>();
        long remaining = 64L * 1024 * 1024;
        org.opengauss.milvus.schema.FieldDefinition field =
                plan.collection.field(plan.index.getFieldName());
        for (BaseVector vector : request.getData()) {
            String encoded = VectorCodec.query(field, vector);
            if (plan.metric == Metric.COSINE) {
                Checks.require(hasNonzeroComponent(encoded), "COSINE requires a nonzero query vector");
            }
            remaining -= encoded.length() + 3L;
            Checks.require(remaining >= 0, "Encoded vector batch exceeds 64MiB");
            result.add(encoded);
        }
        return result;
    }

    private static boolean hasNonzeroComponent(String encoded) {
        // Dense literals use Float.toString, so both signed zeros contain only zero digits.
        for (int index = 0; index < encoded.length(); index++) {
            char digit = encoded.charAt(index);
            if (digit >= '1' && digit <= '9') {
                return true;
            }
        }
        return false;
    }

    private String command(SearchPlan plan, String queryVector) {
        if (plan.index.isBm25()) {
            return textCommand(plan);
        }

        String ranged =
                "SELECT * FROM ("
                        + eligible(plan, queryVector)
                        + ") \"__scored\" WHERE "
                        + plan.options.rangePredicate();
        if (plan.options.group().isPresent()) {
            return "SELECT * FROM (SELECT \"__scored_group\".*,row_number() OVER (PARTITION BY"
                    + " \"__group\" ORDER BY \"__distance\",\"_og_row_id\" DESC) AS"
                    + " \"__group_rank\" FROM ("
                    + ranged
                    + ") \"__scored_group\") \"__ranked\" WHERE \"__group_rank\"=1"
                    + " ORDER BY \"__distance\",\"_og_row_id\" DESC LIMIT ?";
        }
        if (plan.index.isPhysical()) {
            return "SELECT * FROM ("
                    + ranged
                    + " ORDER BY \"__distance\" LIMIT ?) \"__ann\""
                    + " ORDER BY \"__distance\",\"_og_row_id\" DESC";
        }
        return ranged + " ORDER BY \"__distance\",\"_og_row_id\" DESC LIMIT ?";
    }

    private String textCommand(SearchPlan plan) {
        String corpus =
                new org.opengauss.milvus.function.Bm25Catalog(catalog).table(plan.collection);
        String source = catalog.table(plan.collection);
        // Keep eligibility correlated so a join rewrite cannot score rows from the corpus B-tree.
        String candidates =
                "SELECT \"_og_row_id\" AS \"__match\",\"_og_text\" <&> ? AS \"__score\" FROM "
                        + corpus
                        + " corpus_row WHERE EXISTS (SELECT 1 FROM "
                        + source
                        + " eligible WHERE eligible.\"_og_row_id\"=corpus_row.\"_og_row_id\" AND ("
                        + RowSelection.visible(plan.collection)
                        + ") AND ("
                        + plan.scope.predicate()
                        + ") AND ("
                        + plan.filter.sql()
                        + ") OFFSET 0) ORDER BY \"__score\" DESC LIMIT ?";
        String fields = plan.projection.columns();
        return "SELECT "
                + PersistentCatalog.quote(plan.collection.primary().column())
                + " AS \"__id\",-candidates.\"__score\" AS \"__distance\""
                + (fields.isEmpty() ? "" : "," + fields)
                + ",source.\"_og_row_id\" AS \"_og_row_id\" FROM ("
                + candidates
                + ") candidates JOIN "
                + source
                + " source ON source.\"_og_row_id\"=candidates.\"__match\""
                + " ORDER BY \"__distance\",\"_og_row_id\" DESC";
    }

    private String eligible(SearchPlan plan, String queryVector) {
        String fields = plan.projection.columns();
        String group =
                plan.options.group().isPresent()
                        ? ","
                                + PersistentCatalog.quote(plan.options.group().get().column())
                                + " AS \"__group\""
                        : "";
        org.opengauss.milvus.schema.FieldDefinition vector =
                plan.collection.field(plan.index.getFieldName());
        return "SELECT "
                + PersistentCatalog.quote(plan.collection.primary().column())
                + " AS \"__id\",("
                + distance(vector, plan.metric, plan.index.isPhysical(), queryVector)
                + ") AS \"__distance\""
                + (fields.isEmpty() ? "" : "," + fields)
                + ",\"_og_row_id\""
                + group
                + " FROM "
                + catalog.table(plan.collection)
                + " WHERE ("
                + RowSelection.visible(plan.collection)
                + ") AND " + vector.searchColumn() + " IS NOT NULL AND ("
                + plan.scope.predicate()
                + ") AND ("
                + plan.filter.sql()
                + ")";
    }

    private String distance(
            org.opengauss.milvus.schema.FieldDefinition field, Metric metric,
            boolean isPhysical, String queryVector) {
        String column = PersistentCatalog.quote(field.searchColumn());
        String cast = "::" + field.searchSqlType();
        if (isPhysical && field.usesHalfExpression()) {
            column = field.indexExpression();
            cast = "::pg_catalog.halfvec(" + field.getDimension() + ")";
        }
        String expression = column + " " + metric.operator() + " " + queryVector + cast;
        if (metric == Metric.JACCARD && !isPhysical) {
            String zero = "repeat('0'," + field.getDimension() + ")" + cast;
            return "CASE WHEN "
                    + column
                    + "="
                    + zero
                    + " AND " + queryVector
                    + cast
                    + "="
                    + zero
                    + " THEN 0 ELSE "
                    + expression
                    + " END";
        }
        if (metric == Metric.COSINE && !isPhysical) {
            return "COALESCE(NULLIF((" + expression + "), 'NaN'::float8), 1.0::float8)";
        }
        return expression;
    }

    private List<List<SearchResp.SearchResult>> read(
            SqlContext sql, List<String> vectors, SearchPlan plan, SearchReq request) throws SQLException {
        RouteBatch batch = new RouteBatch();
        appendRoute(batch, plan, request, vectors);
        String query = String.join(" UNION ALL ", batch.statements) + ORDER;
        sql.scan(query, batch.parameters, plan.wirePageSize(),
                rows -> readRows(sql, rows, batch.groups, request.getOffset(), true));
        return groups(batch.groups);
    }

    private List<List<SearchResp.SearchResult>> readLargeBatch(
            SqlContext sql, List<String> vectors, SearchPlan plan, SearchReq request) throws SQLException {
        // One statement fixes the data view for every query position without duplicating the SQL
        // or all common bindings. Each lateral scan retains its own ORDER BY and LIMIT.
        String query = "SELECT (probe.ordinal - 1) AS \"__query\", hits.*"
                + " FROM jsonb_array_elements_text(?::jsonb) WITH ORDINALITY AS probe(vector, ordinal)"
                + " CROSS JOIN LATERAL (" + command(plan, "probe.vector") + ") hits" + ORDER;
        List<Object> parameters = new ArrayList<>();
        parameters.add(new com.google.gson.Gson().toJson(vectors));
        parameters.addAll(commonBindings(plan, request));
        Checks.require(parameters.size() <= EntityWriter.MAX_JDBC_PARAMETERS, "Search binding budget exceeded");
        List<QueryGroup> queries = new ArrayList<>(vectors.size());
        for (int index = 0; index < vectors.size(); index++) {
            queries.add(new QueryGroup(plan));
        }
        sql.scan(query, parameters, plan.wirePageSize(),
                rows -> readRows(sql, rows, queries, request.getOffset(), false));
        return groups(queries);
    }

    private List<List<SearchResp.SearchResult>> groups(List<QueryGroup> queries) {
        List<List<SearchResp.SearchResult>> result = new ArrayList<>(queries.size());
        for (QueryGroup query : queries) {
            result.add(query.hits);
        }
        return result;
    }

    private int readRows(
            SqlContext sql, java.sql.ResultSet rows, List<QueryGroup> groups, long offset, boolean shouldCheckOrdinal)
            throws SQLException {
        int count = 0;
        while (rows.next()) {
            sql.checkBudget();
            int index = rows.getInt(1);
            if (shouldCheckOrdinal) {
                Checks.require(index >= 0 && index < groups.size(), "Invalid search query ordinal");
            }
            groups.get(index).accept(rows, offset);
            count++;
        }
        return count;
    }

    private List<Object> bindings(String vector, SearchPlan plan, SearchReq request) {
        List<Object> values = new ArrayList<>();
        values.add(vector);
        if (plan.metric == Metric.JACCARD && !plan.index.isPhysical()) {
            values.add(vector);
        }
        values.addAll(commonBindings(plan, request));
        return values;
    }

    private List<Object> commonBindings(SearchPlan plan, SearchReq request) {
        List<Object> values = new ArrayList<>();
        values.addAll(plan.scope.parameters());
        values.addAll(plan.filter.parameters());
        values.addAll(plan.options.rangeParameters());
        values.add(request.getLimit() + request.getOffset());
        return values;
    }

    PreparedRoutes prepareRoutes(SqlContext sql, List<SearchReq> requests) throws SQLException {
        List<SearchPlan> plans = new ArrayList<>();
        List<List<String>> encoded = new ArrayList<>();
        for (SearchReq request : requests) {
            validate(request);
            SearchPlan plan = prepare(sql, request);
            List<String> values = encode(request, plan);
            Checks.require(
                    encoded.isEmpty() || encoded.get(0).size() == values.size(),
                    "Hybrid routes require matching query counts");
            plans.add(plan);
            encoded.add(values);
        }
        return new PreparedRoutes(requests, plans, encoded);
    }

    private void configureRoutes(SqlContext sql, List<SearchPlan> plans) throws SQLException {
        java.util.Map<String, Integer> settings = new java.util.LinkedHashMap<>();
        for (SearchPlan plan : plans) {
            for (java.util.Map.Entry<String, Integer> value : plan.options.settings().entrySet()) {
                Integer previous = settings.putIfAbsent(value.getKey(), value.getValue());
                Checks.require(
                        previous == null || previous.equals(value.getValue()),
                        "Conflicting per-route session tuning is not supported");
            }
        }
        for (SearchPlan plan : plans) {
            configure(sql, plan.options);
            if (plan.index.isBm25()) {
                new org.opengauss.milvus.function.Bm25Catalog(catalog).configure(sql, plan.index);
            }
        }
    }

    private List<SearchResp> readRoutes(SqlContext sql, PreparedRoutes routes) throws SQLException {
        configureRoutes(sql, routes.plans);
        RouteBatch batch = new RouteBatch();
        for (int route = 0; route < routes.plans.size(); route++) {
            appendRoute(batch, routes.plans.get(route), routes.requests.get(route), routes.encoded.get(route));
        }
        String query = String.join(" UNION ALL ", batch.statements) + ORDER;
        int pageSize = routes.plans.stream().mapToInt(SearchPlan::wirePageSize).min().getAsInt();
        sql.scan(query, batch.parameters, pageSize, rows -> readRows(sql, rows, batch.groups, 0L, true));
        List<SearchResp> result = new ArrayList<>();
        int queries = routes.encoded.get(0).size();
        for (int route = 0; route < routes.plans.size(); route++) {
            List<List<SearchResp.SearchResult>> groups = new ArrayList<>();
            for (int index = 0; index < queries; index++) {
                groups.add(batch.groups.get(route * queries + index).hits);
            }
            result.add(SearchResp.builder().searchResults(groups).build());
        }
        return result;
    }

    private void appendRoute(RouteBatch batch, SearchPlan plan, SearchReq request, List<String> vectors) {
        String command = command(plan, "?");
        for (String vector : vectors) {
            String statement = "(SELECT " + batch.groups.size()
                    + " AS \"__query\",\"__hits\".* FROM (" + command + ") \"__hits\")";
            List<Object> parameters = bindings(vector, plan, request);
            batch.sqlLength += statement.length() + 11;
            Checks.require(
                    batch.sqlLength <= 1048500
                            && batch.parameters.size() + parameters.size() <= EntityWriter.MAX_JDBC_PARAMETERS,
                    "Search SQL or binding budget exceeded");
            batch.statements.add(statement);
            batch.parameters.addAll(parameters);
            batch.groups.add(new QueryGroup(plan));
        }
    }

    private static final class QueryGroup {
        private final SearchPlan plan;
        private final Set<Object> seen = new HashSet<>();
        private final List<SearchResp.SearchResult> hits = new ArrayList<>();
        private long skipped;

        private QueryGroup(SearchPlan plan) {
            this.plan = plan;
        }

        private void accept(java.sql.ResultSet rows, long offset) throws SQLException {
            Object id = EntityCodec.decode(plan.collection.primary(), rows, 2).orElse(null);
            if (!seen.add(id) || skipped++ < offset) {
                return;
            }
            SearchResp.SearchResult hit =
                    SearchResp.SearchResult.builder()
                            .id(id)
                            .primaryKey(plan.collection.primary().getName())
                            .score(plan.options.round(plan.metric.score(rows.getDouble(3))))
                            .entity(plan.projection.decode(rows, 4))
                            .build();
            hits.add(hit);
        }
    }

    private static final class SearchPlan {
        private final CollectionDefinition collection;
        private final IndexDefinition index;
        private final Projection projection;
        private final Metric metric;
        private final SearchOptions options;
        private final org.opengauss.milvus.expression.SqlFilter filter;
        private final org.opengauss.milvus.partition.PartitionScope scope;

        private SearchPlan(
                CollectionDefinition collection,
                IndexDefinition index,
                SearchReq request,
                org.opengauss.milvus.expression.SqlFilter filter,
                org.opengauss.milvus.partition.PartitionScope scope) {
            this.collection = collection;
            this.index = index;
            this.projection = Projection.of(collection, request.getOutputFields(), false);
            this.metric = Metric.from(index.getMetric());
            this.options = SearchOptions.from(request, index, collection);
            this.filter = filter;
            this.scope = scope;
        }

        private int wirePageSize() {
            return projection.wirePageSize(Projection.wireFieldBytes(collection.primary()));
        }
    }

    final class PreparedRoutes {
        private final List<SearchReq> requests;
        private final List<SearchPlan> plans;
        private final List<List<String>> encoded;

        private PreparedRoutes(
                List<SearchReq> requests, List<SearchPlan> plans, List<List<String>> encoded) {
            this.requests = requests;
            this.plans = plans;
            this.encoded = encoded;
        }

        List<Metric> metrics() {
            List<Metric> result = new ArrayList<>();
            for (SearchPlan plan : plans) {
                result.add(plan.metric);
            }
            return result;
        }

        List<SearchResp> read(SqlContext sql) throws SQLException {
            return readRoutes(sql, this);
        }
    }

    private static final class RouteBatch {
        private final List<String> statements = new ArrayList<>();
        private final List<Object> parameters = new ArrayList<>();
        private final List<QueryGroup> groups = new ArrayList<>();
        private long sqlLength;
    }
}
