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

import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.vector.request.SearchIteratorReqV2;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.response.SearchResp;

import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.iterator.IteratorRegistry;
import org.opengauss.milvus.iterator.OpenGaussSearchIterator;
import org.opengauss.milvus.schema.Checks;

import java.util.Objects;

/**
 * Adapts finite V2 iterator requests to the same validated bounded search execution path.
 *
 * @since 0.1.0
 */
public final class SearchIteratorFactory {
    private final JdbcSession session;
    private final IteratorRegistry registry;
    private final int timeout;

    /**
     * Binds finite snapshots to their owning client's execution and resource limits.
     *
     * @param session the owned search execution session
     * @param registry the shared iterator ownership registry
     * @param timeout the snapshot lifetime budget in seconds
     */
    public SearchIteratorFactory(JdbcSession session, IteratorRegistry registry, int timeout) {
        this.session = session;
        this.registry = registry;
        this.timeout = timeout;
    }

    /**
     * Creates one finite independent result snapshot.
     *
     * @param request the official finite single-vector request
     * @return a paged official-result snapshot
     */
    public OpenGaussSearchIterator open(SearchIteratorReqV2 request) {
        validate(request);
        return registry.open(
                registration -> {
                    long deadline =
                            System.nanoTime()
                                    + java.util.concurrent.TimeUnit.SECONDS.toNanos(timeout);
                    SearchResp response =
                            new SearchExecutor(session)
                                    .search(convert(request));
                    return new OpenGaussSearchIterator(
                            response.getSearchResults().get(0),
                            (int) request.getBatchSize(),
                            deadline,
                            registration);
                });
    }

    private static SearchReq convert(SearchIteratorReqV2 request) {
        return SearchReq.builder()
                .databaseName(request.getDatabaseName())
                .collectionName(request.getCollectionName())
                .partitionNames(request.getPartitionNames())
                .annsField(request.getVectorFieldName())
                .metricType(
                        request.getMetricType() == IndexParam.MetricType.INVALID
                                ? null
                                : request.getMetricType())
                .data(request.getVectors())
                .limit(request.getLimit())
                .filter(request.getFilter())
                .filterTemplateValues(request.getFilterTemplateValues())
                .outputFields(request.getOutputFields())
                .roundDecimal(request.getRoundDecimal())
                .searchParams(request.getSearchParams())
                .consistencyLevel(request.getConsistencyLevel())
                .groupByFieldName(request.getGroupByFieldName())
                .build();
    }

    private static void validate(SearchIteratorReqV2 request) {
        Checks.require(
                request.getExternalFilterFunc() == null,
                "External search iterator filters are not supported");
        Checks.require(
                request.getTopK() == request.getLimit(),
                "Search iterator topK conflicts with limit");
        Checks.require(
                request.getVectors() != null && request.getVectors().size() == 1,
                "Search iterator requires one query vector");
        Checks.require(
                request.getLimit() >= 1 && request.getLimit() <= 16384,
                "Search iterator requires an explicit finite limit in 1..16384");
        Checks.require(
                request.getBatchSize() >= 1 && request.getBatchSize() <= 16384,
                "Search iterator batchSize requires 1..16384");
        Checks.require(request != null && request.getClass() == SearchIteratorReqV2.class,
                "Custom SearchIteratorReqV2 subclasses are unsupported");
        SearchIteratorReqV2 defaults = SearchIteratorReqV2.builder().build();
        Checks.require(Objects.equals(request.getClusterId(), defaults.getClusterId()),
                "Unsupported parameter: clusterId");
        Checks.require(Objects.equals(request.isIgnoreGrowing(), defaults.isIgnoreGrowing()),
                "Unsupported parameter: ignoreGrowing");
        Checks.require(Objects.equals(request.getTimezone(), defaults.getTimezone()),
                "Unsupported parameter: timezone");
        Checks.require(Objects.equals(request.getExternalFilterFunc(), defaults.getExternalFilterFunc()),
                "Unsupported parameter: externalFilterFunc");
        Checks.require(Objects.equals(request.getRlsPrincipal(), defaults.getRlsPrincipal()),
                "Unsupported parameter: rlsPrincipal");
        Checks.require(Objects.equals(request.getSkipRls(), defaults.getSkipRls()),
                "Unsupported parameter: skipRls");
    }
}
