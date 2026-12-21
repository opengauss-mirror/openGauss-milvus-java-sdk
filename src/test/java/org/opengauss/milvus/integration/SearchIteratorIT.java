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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryIteratorReq;
import io.milvus.v2.service.vector.request.SearchIteratorReqV2;
import io.milvus.v2.service.vector.request.UpsertReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.SearchResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.iterator.OpenGaussQueryIterator;
import org.opengauss.milvus.iterator.OpenGaussSearchIterator;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Verifies finite snapshots, real payload rejection and shared iterator ownership on openGauss.
 *
 * @since 0.1.0
 */
public class SearchIteratorIT {
    @Test
    public void snapshotRetainsOriginalValuesAfterWritesAndRequestMutation() throws Exception {
        String name = "search_iterator_view";
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            prepare(client, name, 16, "original");
            SearchIteratorReqV2 request = request(name).limit(7).build();
            try (OpenGaussSearchIterator iterator = client.searchIteratorV2(request)) {
                client.upsert(
                        UpsertReq.builder()
                                .collectionName(name)
                                .data(Collections.singletonList(InsertIT.row(1L, "changed")))
                                .build());
                request.setCollectionName("missing");
                request.getVectors().clear();
                List<SearchResp.SearchResult> first = iterator.next();
                assertEquals(3, first.size());
                assertEquals(1L, first.get(0).getId());
                assertEquals(1F, first.get(0).getScore(), 0F);
                assertEquals("original", first.get(0).getEntity().get("title"));
                assertEquals(3, iterator.next().size());
                assertEquals(1, iterator.next().size());
                assertTrue(iterator.next().isEmpty());
            }
        }
    }

    @Test
    public void snapshotFetchesCandidatesInBoundedBatches() throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(source)) {
            String name = "search_iterator_fetch_batches";
            prepare(client, name, 130, "candidate");
            java.util.concurrent.atomic.AtomicInteger fetches = new java.util.concurrent.atomic.AtomicInteger();
            source.beforeFetch(() -> fetches.incrementAndGet());
            try (OpenGaussSearchIterator iterator = client.searchIteratorV2(
                    request(name).limit(130).batchSize(130).build())) {
                assertEquals(130, iterator.next().size());
                assertEquals(3, fetches.get());
            }
        }
    }

    @Test
    public void queryAndSearchShareEightSlotsWithoutExtraSnapshotConnections()
            throws Exception {
        SearchSqlTrace source = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(source)) {
            prepare(client, "search_iterator_quota", 16, "quota");
            List<OpenGaussQueryIterator> cursors = new ArrayList<>();
            for (int index = 0; index < 7; index++) {
                cursors.add(
                        client.queryIterator(
                                QueryIteratorReq.builder()
                                        .collectionName("search_iterator_quota")
                                        .batchSize(2)
                                        .build()));
            }
            try (Connection lastBorrowed = source.latestConnection();
                    OpenGaussSearchIterator snapshot =
                            client.searchIteratorV2(
                                    request("search_iterator_quota").limit(7).build())) {
                assertTrue(lastBorrowed == source.latestConnection());
                assertThrows(
                        OpenGaussMilvusException.class,
                        () ->
                                client.searchIteratorV2(
                                        request("search_iterator_quota").limit(1).build()));
                snapshot.close();
                OpenGaussSearchIterator tracked =
                        client.searchIteratorV2(request("search_iterator_quota").limit(1).build());
                client.close();
                assertThrows(OpenGaussMilvusException.class, () -> tracked.next());
                for (OpenGaussQueryIterator cursor : cursors) {
                    assertThrows(OpenGaussMilvusException.class, () -> cursor.next());
                }
            }
        }
    }

    @Test
    public void largePayloadSnapshotSucceedsWithoutRetainingAPortal() throws Exception {
        String name = "search_iterator_payload";
        SearchSqlTrace source = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(source)) {
            prepare(client, name, 300, String.join("", Collections.nCopies(65535, "x")));
            try (OpenGaussSearchIterator snapshot =
                    client.searchIteratorV2(request(name).limit(300).batchSize(300).build())) {
                assertEquals(300, snapshot.next().size());
            }
            assertNoSnapshotPortal(source);
            try (OpenGaussSearchIterator recovered =
                    client.searchIteratorV2(request(name).limit(1).build())) {
                assertEquals(1, recovered.next().size());
            }
        }
    }

    private static void assertNoSnapshotPortal(SearchSqlTrace source) throws Exception {
        Connection owned = source.latestConnection();
        try (Statement query = owned.createStatement();
                ResultSet rows =
                        query.executeQuery(
                                "SELECT count(*) FROM pg_cursors WHERE"
                                        + " name LIKE '_og_mj_snapshot_%'")) {
            assertTrue(rows.next());
            assertEquals(0L, rows.getLong(1));
        } finally {
            owned.rollback();
        }
    }

    @Test
    public void anExpiredFiniteSnapshotReleasesItsResultAndRejectsFurtherNext() throws Exception {
        try (OpenGaussMilvusClient client = TestConnections.client(new SearchSqlTrace(), 1)) {
            prepare(client, "search_iterator_deadline", 16, "budget");
            try (OpenGaussSearchIterator iterator =
                    client.searchIteratorV2(request("search_iterator_deadline").limit(7).build())) {
                Thread.sleep(1100);
                OpenGaussMilvusException expired =
                        assertThrows(OpenGaussMilvusException.class, () -> iterator.next());
                assertEquals("HYT00", expired.getSqlState());
                assertThrows(OpenGaussMilvusException.class, () -> iterator.next());
                iterator.close();
            }
        }
    }

    @Test
    public void unboundedAndCallbackRequestsAreExplicitlyRejected() throws Exception {
        try (OpenGaussMilvusClient client = IntegrationSupport.client()) {
            assertThrows(
                    OpenGaussMilvusException.class,
                    () -> client.searchIteratorV2(request("missing").build()));
            assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            client.searchIteratorV2(
                                    request("missing").limit(1).batchSize(0).build()));
            assertThrows(
                    OpenGaussMilvusException.class,
                    () ->
                            client.searchIteratorV2(
                                    request("missing")
                                            .limit(1)
                                            .externalFilterFunc(values -> values)
                                            .build()));
        }
    }

    private static SearchIteratorReqV2.SearchIteratorReqV2Builder request(String name) {
        return SearchIteratorReqV2.builder()
                .collectionName(name)
                .batchSize(3)
                .vectors(
                        new ArrayList<>(
                                Collections.singletonList(new FloatVec(Arrays.asList(0F, 1F)))))
                .outputFields(Collections.singletonList("title"));
    }

    private static void prepare(
            OpenGaussMilvusClient client, String name, int count, String title) {
        CreateCollectionReq schema = SchemaTest.request(name, DataType.Int64, false);
        schema.getCollectionSchema().getFieldSchemaList().get(2).setMaxLength(65535);
        client.createCollection(schema);
        List<JsonObject> rows = new ArrayList<>();
        for (long key = 1; key <= count; key++) {
            JsonObject row = InsertIT.row(key, title);
            row.add("embedding", JsonParser.parseString("[" + key + ",1]"));
            rows.add(row);
        }
        client.insert(InsertReq.builder().collectionName(name).data(rows).build());
        QueryIT.load(client, name);
    }
}
