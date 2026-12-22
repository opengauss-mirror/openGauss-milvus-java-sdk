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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.vector.request.DeleteReq;
import io.milvus.v2.service.vector.request.QueryIteratorReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.UpsertReq;
import io.milvus.v2.service.vector.response.DeleteResp;
import io.milvus.v2.service.vector.response.UpsertResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.TestConnections;
import org.opengauss.milvus.connection.CursorLease;
import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.iterator.IteratorRegistry;
import org.opengauss.milvus.iterator.OpenGaussQueryIterator;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

import javax.sql.DataSource;

/**
 * Verifies retirement binding budget decoupling while keeping 10,000 business limits intact.
 *
 * @since 0.1.0
 */
public class RowSelectionTest {
    private static final int MAX_LOGICAL_ITEMS = 10000;

    @Test
    public void queryRanksMatchingVersionsWhileCountIncludesAllMatches() {
        CollectionDefinition collection = partitionedCollection("query_versions");
        VectorSqlStubs.Harness harness = new VectorSqlStubs.Harness().collection(collection)
                .rowsProvider(item -> item.sql.startsWith("SELECT count(*)")
                        ? Collections.singletonList(new Object[] {2L}) : Collections.emptyList());
        try (JdbcSession session = harness.openSession(collection.getName())) {
            QueryReader reader = new QueryReader(session);
            reader.query(QueryReq.builder().collectionName(collection.getName())
                    .ids(Collections.singletonList(7L)).partitionNames(Collections.singletonList("p1"))
                    .filter("title == 'old'").outputFields(Collections.emptyList()).limit(3).offset(1).build());
            VectorSqlStubs.RecordedSql query = latestCommand(harness);
            assertTrue(query.sql.contains("\"f100\" IN (?)") && query.sql.indexOf("\"f100\" IN (?)")
                    < query.sql.indexOf(") latest WHERE"));
            assertEquals(Arrays.asList(7L, "p1", "old", 3L, 1L), query.bindings);

            Object count = reader.query(QueryReq.builder().collectionName(collection.getName())
                    .ids(Collections.singletonList(7L)).partitionNames(Collections.singletonList("p1"))
                    .filter("title == 'old'").outputFields(Collections.singletonList("count(*)")).build())
                    .getQueryResults().get(0).getEntity().get("count(*)");
            assertEquals(2L, count);
            VectorSqlStubs.RecordedSql aggregate = harness.executed().stream()
                    .filter(item -> item.sql.startsWith("SELECT count(*)")).findFirst().get();
            assertTrue(aggregate.sql.contains("NOT \"_og_deleted\""));
            assertTrue(aggregate.sql.contains("\"f102\""));
            assertEquals(0, countOccurrences(aggregate.sql, "__version_rank"));
            assertEquals(Arrays.asList(7L, "p1", "old"), aggregate.bindings);
        }
    }

    @Test
    public void snapshotAndCursorFilterBeforeRankingAndPagination() {
        for (long limit : new long[] {3L, -1L}) {
            CollectionDefinition collection = partitionedCollection("iterator_versions");
            VectorSqlStubs.Harness harness = new VectorSqlStubs.Harness().collection(collection);
            try (JdbcSession session = harness.openSession(collection.getName());
                    IteratorRegistry registry = new IteratorRegistry()) {
                QueryIteratorFactory factory = new QueryIteratorFactory(session, registry);
                QueryIteratorReq request = QueryIteratorReq.builder().collectionName(collection.getName())
                        .partitionNames(Collections.singletonList("p1")).expr("title == 'old'")
                        .outputFields(Collections.emptyList()).limit(limit).offset(1).batchSize(2).build();
                QueryIteratorFactory.ReadPlan plan = session.run(sql -> factory.plan(sql, request));
                assertFilterBeforeRankingAndPagination(plan.command());
                assertEquals(Arrays.asList("p1", "old", limit, 1L), plan.parameters());
            }
        }
    }

    private static VectorSqlStubs.RecordedSql latestCommand(VectorSqlStubs.Harness harness) {
        VectorSqlStubs.RecordedSql command = harness.executed().stream()
                .filter(item -> item.sql.contains("__version_rank")).findFirst().get();
        assertFilterBeforeRankingAndPagination(command.sql);
        return command;
    }

    private static void assertFilterBeforeRankingAndPagination(String sql) {
        assertTrue(sql.contains("row_number() OVER (PARTITION BY \"f100\" ORDER BY \"_og_row_id\" DESC)"));
        int rank = sql.indexOf(") latest WHERE \"__version_rank\"=1");
        int partition = sql.indexOf("\"_og_partition\" IN (?)");
        int visible = sql.indexOf("NOT \"_og_deleted\"");
        assertTrue(visible >= 0 && visible < partition && partition < rank);
        int filter = sql.indexOf("\"f102\"", partition);
        assertTrue(partition < filter && filter < rank);
        assertTrue(sql.indexOf("ORDER BY \"f100\" LIMIT NULLIF(?,-1) OFFSET ?") > rank);
    }

    @Test
    public void failedCloseAndExhaustionReturnCursorSlots() throws SQLException {
        CollectionDefinition collection = partitionedCollection("cursor_cleanup");
        Projection projection = Projection.of(collection, Collections.emptyList(), true);
        VectorSqlStubs.Harness harness = new VectorSqlStubs.Harness()
                .rowsProvider(item -> item.sql.startsWith("FETCH FORWARD 2 ")
                        ? Collections.singletonList(new Object[] {7L}) : Collections.emptyList());
        DataSource source = harness.dataSource(collection.getName());
        try (IteratorRegistry registry = new IteratorRegistry()) {
            for (boolean exhaust : new boolean[] {false, true}) {
                for (int attempt = 0; attempt < 8; attempt++) {
                    try (Connection connection = source.getConnection()) {
                        OpenGaussQueryIterator iterator = openIterator(registry, connection, projection);
                        harness.failNextRollback(new SQLException("Cursor rollback failed", "08006"));
                        assertRollbackFailure(iterator, exhaust);
                    }
                }
                try (Connection connection = source.getConnection()) {
                    openIterator(registry, connection, projection).close();
                }
            }
        }
    }

    private static OpenGaussQueryIterator openIterator(
            IteratorRegistry registry, Connection connection, Projection projection) throws SQLException {
        connection.setAutoCommit(false);
        return registry.open(registration -> {
            CursorLease lease = TestConnections.uninitializedCursor(connection, 10);
            registration.retain(lease);
            return new OpenGaussQueryIterator(lease, projection, 2, registration);
        });
    }

    private static void assertRollbackFailure(OpenGaussQueryIterator iterator, boolean exhaust) {
        OpenGaussMilvusException failure = exhaust
                ? assertThrows(OpenGaussMilvusException.class, iterator::next)
                : assertThrows(OpenGaussMilvusException.class, iterator::close);
        assertEquals("08006", failure.getSqlState());
        assertTrue(failure.getCause() instanceof SQLException);
        assertEquals("08006", ((SQLException) failure.getCause()).getSQLState());
        assertEquals("unknown", failure.getCommitOutcome());
        assertEquals(0, failure.getSuppressed().length);
        iterator.close();
        if (exhaust) {
            assertTrue(iterator.next().isEmpty());
        } else {
            OpenGaussMilvusException closed = assertThrows(OpenGaussMilvusException.class, iterator::next);
            assertEquals(OpenGaussMilvusException.closed().getMessage(), closed.getMessage());
        }
    }

    @Test
    public void retireDecouplesPartitionBindingsFromBusinessLimit() {
        CollectionDefinition collection = partitionedCollection("retire_budget_direct");
        List<Object> maxIds = sequentialIds(MAX_LOGICAL_ITEMS);
        List<Object> bound = new ArrayList<>();
        String predicate = RowSelection.predicate(collection.primary(), maxIds, bound);
        assertEquals(MAX_LOGICAL_ITEMS, bound.size());
        assertTrue(predicate.startsWith("\"f100\" IN ("));

        List<Object> tooManyIds = sequentialIds(MAX_LOGICAL_ITEMS + 1);
        OpenGaussMilvusException overIds = assertThrows(
                OpenGaussMilvusException.class,
                () -> RowSelection.predicate(collection.primary(), tooManyIds, new ArrayList<>()));
        assertTrue(overIds.getMessage().contains("IDs exceed the query binding budget"));

        VectorSqlStubs.Harness harness = new VectorSqlStubs.Harness().collection(collection);
        try (JdbcSession session = harness.openSession("retire_budget_direct")) {
            PersistentCatalog catalog = new PersistentCatalog(session);
            session.run(sql -> {
                RowSelection.retire(sql, catalog, collection, "TRUE",
                        Collections.nCopies(MAX_LOGICAL_ITEMS + 1, 1L));
                RowSelection.retire(sql, catalog, collection, "TRUE",
                        Collections.nCopies(MAX_LOGICAL_ITEMS + 2, 1L));
                return Boolean.TRUE;
            });
            OpenGaussMilvusException overRetire = assertThrows(
                    OpenGaussMilvusException.class,
                    () -> session.run(sql -> {
                        RowSelection.retire(sql, catalog, collection, "TRUE",
                                Collections.nCopies(MAX_LOGICAL_ITEMS + 3, 1L));
                        return Boolean.TRUE;
                    }));
            assertTrue(overRetire.getMessage().contains("Retirement binding budget exceeded"));
        }
    }

    @Test
    public void jsonPathNotInDeleteExcludesMissingAndNullValues() {
        assertJsonDelete("payload[\"x\"] not in []", Collections.singletonList("x"));
        assertJsonDelete("payload[\"x\"] not in ['a']", Arrays.asList("x", "x", "\"a\"", "x", "\"a\""));
    }

    private static void assertJsonDelete(String filter, List<String> bindings) {
        CreateCollectionReq request = SchemaTest.request("delete_json", DataType.Int64, false);
        request.getCollectionSchema()
                .addField(AddFieldReq.builder().fieldName("payload").dataType(DataType.JSON).build());
        CollectionDefinition collection = CollectionDefinition.fromRequest(request);
        VectorSqlStubs.Harness harness = new VectorSqlStubs.Harness().collection(collection)
                .rowsProvider(query -> Collections.singletonList(new Object[] {0L}));
        try (JdbcSession session = harness.openSession(collection.getName())) {
            new EntityDeleter(session).delete(DeleteReq.builder()
                    .collectionName(collection.getName()).filter(filter).build());
            VectorSqlStubs.RecordedSql update = findRetireUpdate(harness.executed());
            assertTrue(update.sql.contains("SET \"_og_deleted\"=TRUE WHERE "));
            assertTrue(update.sql.contains("COALESCE(pg_catalog.jsonb_typeof((\"f103\" -> ?)) <> 'null', FALSE)"));
            assertEquals(bindings.size(), countOccurrences(update.sql, "?"));
            assertEquals(bindings, update.bindings);
        }
    }

    @Test
    public void partitionedDeleteTenThousandIdsKeepsBothPredicates() {
        CollectionDefinition collection = partitionedCollection("delete_partition_10k");
        VectorSqlStubs.Harness harness = new VectorSqlStubs.Harness().collection(collection);
        try (JdbcSession session = harness.openSession("delete_partition_10k")) {
            EntityDeleter deleter = new EntityDeleter(session);
            DeleteResp resp = deleter.delete(DeleteReq.builder()
                    .collectionName(collection.getName())
                    .partitionName("p1")
                    .ids(sequentialIds(MAX_LOGICAL_ITEMS))
                    .build());
            assertEquals(MAX_LOGICAL_ITEMS, resp.getDeleteCnt());

            VectorSqlStubs.RecordedSql update = findRetireUpdate(harness.executed());
            assertEquals(2, countOccurrences(update.sql, "\"_og_partition\" IN (?)"));
            assertEquals(MAX_LOGICAL_ITEMS + 2, update.bindings.size());
            assertEquals("p1", update.bindings.get(0));
            assertEquals(1L, update.bindings.get(1));
            assertEquals((long) MAX_LOGICAL_ITEMS, update.bindings.get(MAX_LOGICAL_ITEMS));
            assertEquals("p1", update.bindings.get(MAX_LOGICAL_ITEMS + 1));

            OpenGaussMilvusException overLimit = assertThrows(
                    OpenGaussMilvusException.class,
                    () -> deleter.delete(DeleteReq.builder()
                            .collectionName(collection.getName())
                            .partitionName("p1")
                            .ids(sequentialIds(MAX_LOGICAL_ITEMS + 1))
                            .build()));
            assertTrue(overLimit.getMessage().contains("IDs exceed the query binding budget"));
        }
    }

    @Test
    public void partitionedUpsertTenThousandRowsEnforcesLimit() {
        CollectionDefinition collection = partitionedCollection("upsert_partition_10k");
        VectorSqlStubs.Harness harness = new VectorSqlStubs.Harness()
                .collection(collection)
                .rowsProvider(recorded -> {
                    if (recorded.sql.startsWith("INSERT INTO ")) {
                        int columnsPerRow = 4; // pk, vector, title, _og_partition
                        int count = recorded.bindings.size() / columnsPerRow;
                        List<Object[]> returned = new ArrayList<>(count);
                        for (int index = 0; index < count; index++) {
                            Object pk = recorded.bindings.get(index * columnsPerRow);
                            returned.add(new Object[] {(long) (index + 1), pk});
                        }
                        return returned;
                    }
                    return Collections.emptyList();
                });
        try (JdbcSession session = harness.openSession("upsert_partition_10k")) {
            EntityUpserter upserter = new EntityUpserter(session);
            List<JsonObject> rows = upsertRows(MAX_LOGICAL_ITEMS);
            UpsertResp resp = upserter.upsert(UpsertReq.builder()
                    .collectionName(collection.getName())
                    .partitionName("p1")
                    .data(rows)
                    .build());
            assertEquals(MAX_LOGICAL_ITEMS, resp.getUpsertCnt());

            VectorSqlStubs.RecordedSql update = findRetireUpdate(harness.executed());
            assertEquals(1, countOccurrences(update.sql, "\"_og_partition\" IN (?)"));
            assertEquals(MAX_LOGICAL_ITEMS + 1, update.bindings.size());
            assertEquals("p1", update.bindings.get(MAX_LOGICAL_ITEMS));

            List<JsonObject> tooMany = new ArrayList<>(rows);
            tooMany.add(row(MAX_LOGICAL_ITEMS + 1L));
            OpenGaussMilvusException overLimit = assertThrows(
                    OpenGaussMilvusException.class,
                    () -> upserter.upsert(UpsertReq.builder()
                            .collectionName(collection.getName())
                            .partitionName("p1")
                            .data(tooMany)
                            .build()));
            assertTrue(overLimit.getMessage().contains("at most 10000 rows"));
        }
    }

    private static CollectionDefinition partitionedCollection(String name) {
        return CollectionDefinition.fromRequest(SchemaTest.request(name, DataType.Int64, false))
                .withPartitions(true)
                .withPartition("p1", true);
    }

    private static List<Object> sequentialIds(int count) {
        List<Object> ids = new ArrayList<>(count);
        for (int index = 1; index <= count; index++) {
            ids.add((long) index);
        }
        return ids;
    }

    private static List<JsonObject> upsertRows(int count) {
        List<JsonObject> rows = new ArrayList<>(count);
        for (int index = 1; index <= count; index++) {
            rows.add(row(index));
        }
        return rows;
    }

    private static JsonObject row(long id) {
        JsonObject entity = new JsonObject();
        entity.addProperty("custom_key", id);
        JsonArray vec = new JsonArray();
        vec.add(1.0F);
        vec.add(0.0F);
        entity.add("embedding", vec);
        entity.addProperty("title", "r" + id);
        return entity;
    }

    private static VectorSqlStubs.RecordedSql findRetireUpdate(List<VectorSqlStubs.RecordedSql> recorded) {
        for (VectorSqlStubs.RecordedSql item : recorded) {
            if (item.sql.startsWith("UPDATE ") && item.sql.contains("SET \"_og_deleted\"=TRUE")) {
                return item;
            }
        }
        throw new AssertionError("Expected retirement UPDATE SQL");
    }

    private static int countOccurrences(String text, String token) {
        int count = 0;
        int from = 0;
        while ((from = text.indexOf(token, from)) >= 0) {
            count++;
            from += token.length();
        }
        return count;
    }
}
