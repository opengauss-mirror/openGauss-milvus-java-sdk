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

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.SearchResp;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.SchemaTest;

import java.sql.Connection;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Checks real session tuning and restores it on both transaction outcomes.
 *
 * @since 0.1.0
 */
public class AdvancedSearchIT {
    @Test
    public void localAnnTuningIsUsedAndRestoredAfterCommit() throws Exception {
        verifyTuning(IndexParam.IndexType.HNSW, "hnsw_ef_search", "ef", 64);
        verifyTuning(IndexParam.IndexType.IVF_FLAT, "ivfflat_probes", "nprobe", 2);
    }

    private static void verifyTuning(
            IndexParam.IndexType type, String setting, String option, int value) throws Exception {
        String name = "advanced_" + type.name();
        AtomicReference<String> active = new AtomicReference<>();
        SearchSqlTrace trace =
                new SearchSqlTrace(connection -> observe(connection, setting, active));
        try (OpenGaussMilvusClient client = TestConnections.client(trace)) {
            prepare(client, name, type);
            String baseline = trace.settingAfterCall(setting);
            List<SearchResp.SearchResult> hits = tuned(client, name, option, value);
            assertEquals(baseline, trace.settingAfterCall(setting));
            assertEquals(Integer.toString(value), active.get());
            assertEquals(10, hits.size());
            if (type == IndexParam.IndexType.IVF_FLAT) {
                assertEquals(
                        Arrays.asList(513L, 514L, 512L, 515L, 511L, 516L, 510L, 517L, 509L, 518L),
                        keys(hits));
            }
            for (SearchResp.SearchResult hit : hits) {
                double delta =
                        java.math.BigDecimal.valueOf(Long.class.cast(hit.getId()))
                                .subtract(new java.math.BigDecimal("513.25"))
                                .doubleValue();
                assertEquals(Math.pow(delta, 2D), hit.getScore().doubleValue(), 0.00001D);
            }
        }
    }

    @Test
    public void malformedLaterVectorRollsBackEarlierLocalTuning() throws Exception {
        SearchSqlTrace trace = new SearchSqlTrace();
        try (OpenGaussMilvusClient client = TestConnections.client(trace)) {
            String name = "advanced_rollback";
            prepare(client, name, IndexParam.IndexType.IVF_FLAT);
            SearchReq invalid =
                    request(name)
                            .searchParams(Collections.singletonMap("nprobe", 2))
                            .data(
                                    Arrays.asList(
                                            new FloatVec(Arrays.asList(1F, 1F)),
                                            new FloatVec(Collections.singletonList(1F))))
                            .build();
            String baseline = trace.settingAfterCall("ivfflat_probes");
            assertThrows(OpenGaussMilvusException.class, () -> client.search(invalid));
            assertEquals(baseline, trace.settingAfterCall("ivfflat_probes"));
            assertEquals(10, client.search(request(name).build()).getSearchResults().get(0).size());
        }
    }

    private static List<SearchResp.SearchResult> tuned(
            OpenGaussMilvusClient client, String name, String option, int value) {
        return client.search(
                        request(name).searchParams(Collections.singletonMap(option, value)).build())
                .getSearchResults()
                .get(0);
    }

    private static void observe(
            Connection connection, String setting, AtomicReference<String> active) {
        try {
            active.set(SearchSqlTrace.setting(connection, setting));
        } catch (SQLException failure) {
            throw new IllegalStateException(failure);
        }
    }

    private static void prepare(
            OpenGaussMilvusClient client, String name, IndexParam.IndexType type) {
        client.createCollection(SchemaTest.request(name, DataType.Int64, false));
        List<JsonObject> rows = new ArrayList<>();
        for (int key = 1; key <= 1024; key++) {
            JsonObject row = InsertIT.row(key, "synthetic");
            row.add("embedding", JsonParser.parseString("[" + key + ",1]"));
            rows.add(row);
        }
        client.insert(InsertReq.builder().collectionName(name).data(rows).build());
        client.createIndex(AnnIT.index(name, type, IndexParam.MetricType.L2));
        client.loadCollection(LoadCollectionReq.builder().collectionName(name).build());
    }

    private static SearchReq.SearchReqBuilder request(String name) {
        return SearchReq.builder()
                .collectionName(name)
                .data(Collections.singletonList(new FloatVec(Arrays.asList(513.25F, 1F))))
                .limit(10);
    }

    private static List<Long> keys(List<SearchResp.SearchResult> hits) {
        List<Long> result = new ArrayList<>();
        for (SearchResp.SearchResult hit : hits) {
            result.add(Long.class.cast(hit.getId()));
        }
        return result;
    }
}
