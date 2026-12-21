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

import io.milvus.v2.service.vector.request.HybridSearchReq;
import io.milvus.v2.service.vector.response.SearchResp;

import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.ranking.RankerSpec;

/**
 * Prepares every route before reading candidates under one request transaction and statement view.
 *
 * @since 0.1.0
 */
public final class HybridExecutor {
    private final JdbcSession session;

    /**
     * Uses the already frozen namespace and the client's owned physical connection.
     *
     * @param session the serialized request session
     */
    public HybridExecutor(JdbcSession session) {
        this.session = session;
    }

    /**
     * Produces all route candidates and fused DTOs before transaction commit.
     *
     * @param request the caller-owned official hybrid request
     * @return official results in input query order
     */
    public SearchResp search(HybridSearchReq request) {
        HybridRequest parsed = HybridRequest.from(request);
        return session.runBounded(
                sql -> {
                    SearchExecutor executor =
                            new SearchExecutor(session);
                    SearchExecutor.PreparedRoutes routes =
                            executor.prepareRoutes(sql, parsed.routes());
                    RankerSpec ranker = RankerSpec.from(request, routes.metrics());
                    return new HybridFusion(parsed, ranker)
                            .fuse(routes.read(sql), sql::checkBudget);
                });
    }
}
