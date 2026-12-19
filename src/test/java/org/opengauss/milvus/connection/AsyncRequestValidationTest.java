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

package org.opengauss.milvus.connection;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;
import com.google.gson.Gson;
import com.google.gson.JsonObject;
import io.milvus.v2.service.vector.request.AnnSearchReq;
import io.milvus.v2.service.vector.request.HybridSearchReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.vector.HybridRequest;
import java.util.Collections;

/**
 * Preserves business alias validation independently of request copying.
 *
 * @since 0.1.0
 */
public class AsyncRequestValidationTest {
    private static final Gson JSON = new Gson();

    @Test
    public void conflictingSearchAndHybridAliasesAreRejected() {
        JsonObject search = JSON.toJsonTree(SearchReq.builder().collectionName("items").limit(3).build())
                .getAsJsonObject();
        search.addProperty("topK", 2);
        assertTrue(assertThrows(OpenGaussMilvusException.class,
                () -> org.opengauss.milvus.schema.ReadRequestChecks.check(JSON.fromJson(search, SearchReq.class)))
                .getMessage().contains("Conflicting topK and limit"));

        JsonObject hybrid = JSON.toJsonTree(HybridSearchReq.builder().collectionName("items").limit(3).build())
                .getAsJsonObject();
        hybrid.addProperty("topK", 2);
        assertTrue(assertThrows(OpenGaussMilvusException.class,
                () -> HybridRequest.from(JSON.fromJson(hybrid, HybridSearchReq.class)))
                .getMessage().contains("Conflicting hybrid topK and limit"));

        JsonObject route = JSON.toJsonTree(AnnSearchReq.builder().vectorFieldName("embedding").limit(3).build())
                .getAsJsonObject();
        route.addProperty("topK", 2);
        assertTrue(assertThrows(OpenGaussMilvusException.class,
                () -> HybridRequest.from(hybridWith(JSON.fromJson(route, AnnSearchReq.class))))
                .getMessage().contains("Conflicting route topK and limit"));
    }

    @Test
    public void hybridAcceptsExpressionOnlyRoutesAndRejectsConflictingAliases() {
        String expression = "id > 1";
        JsonObject raw = JSON.toJsonTree(AnnSearchReq.builder().vectorFieldName("embedding").limit(3).build())
                .getAsJsonObject();
        raw.addProperty("expr", expression);
        raw.remove("filter");
        AnnSearchReq route = JSON.fromJson(raw, AnnSearchReq.class);
        route.setVectors(Collections.singletonList(new FloatVec(Collections.singletonList(1F))));
        HybridSearchReq request = hybridWith(route);
        assertEquals(expression, HybridRequest.from(request).routes().get(0).getFilter());

        raw.addProperty("filter", "id < 1");
        AnnSearchReq conflicting = JSON.fromJson(raw, AnnSearchReq.class);
        assertTrue(assertThrows(OpenGaussMilvusException.class,
                () -> HybridRequest.from(hybridWith(conflicting)))
                .getMessage().contains("Conflicting route filter and expr"));
    }

    private static HybridSearchReq hybridWith(AnnSearchReq route) {
        return HybridSearchReq.builder().collectionName("items").limit(3)
                .searchRequests(Collections.singletonList(route)).build();
    }
}
