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

import io.milvus.common.clientenum.FunctionType;
import io.milvus.v2.common.ConsistencyLevel;
import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.collection.request.ReleaseCollectionReq;
import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.vector.request.AnnSearchReq;
import io.milvus.v2.service.vector.request.HybridSearchReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.BaseVector;
import io.milvus.v2.service.vector.request.data.EmbeddedText;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.request.ranker.RRFRanker;
import io.milvus.v2.service.vector.request.ranker.WeightedRanker;

import org.opengauss.milvus.OpenGaussMilvusClient;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

/**
 * Concise factory helpers for Milvus V2 schema, index, and search requests in integration tests.
 *
 * @since 0.1.0
 */
final class SchemaDsl {
    private SchemaDsl() {
    }

    static AddFieldReq int64Pk(String name) {
        return AddFieldReq.builder()
                .fieldName(name)
                .dataType(DataType.Int64)
                .isPrimaryKey(true)
                .autoID(false)
                .build();
    }

    static AddFieldReq varcharField(String name, int maxLength, boolean isAnalyzerEnabled) {
        return AddFieldReq.builder()
                .fieldName(name)
                .dataType(DataType.VarChar)
                .maxLength(maxLength)
                .enableAnalyzer(isAnalyzerEnabled)
                .build();
    }

    static AddFieldReq floatVecField(String name, int dimension) {
        return AddFieldReq.builder()
                .fieldName(name)
                .dataType(DataType.FloatVector)
                .dimension(dimension)
                .build();
    }

    static AddFieldReq sparseVecField(String name) {
        return AddFieldReq.builder()
                .fieldName(name)
                .dataType(DataType.SparseFloatVector)
                .build();
    }

    static CreateCollectionReq.Function bm25Function(
            String name, String inputField, String outputField) {
        return CreateCollectionReq.Function.builder()
                .name(name)
                .functionType(FunctionType.BM25)
                .inputFieldNames(Collections.singletonList(inputField))
                .outputFieldNames(Collections.singletonList(outputField))
                .build();
    }

    static IndexParam indexParam(
            String field, String indexName, IndexParam.IndexType type,
            IndexParam.MetricType metric, Map<String, Object> extraParams) {
        IndexParam.IndexParamBuilder builder = IndexParam.builder()
                .fieldName(field)
                .indexType(type)
                .metricType(metric);
        if (indexName != null) {
            builder.indexName(indexName);
        }
        if (extraParams != null) {
            builder.extraParams(extraParams);
        }
        return builder.build();
    }

    static IndexParam flatIndex(String field, IndexParam.MetricType metric) {
        return indexParam(field, null, IndexParam.IndexType.FLAT, metric, null);
    }

    static IndexParam flatIndex(String field, String indexName, IndexParam.MetricType metric) {
        return indexParam(field, indexName, IndexParam.IndexType.FLAT, metric, null);
    }

    static IndexParam hnswIndex(
            String field, String indexName, IndexParam.MetricType metric, Map<String, Object> extraParams) {
        return indexParam(field, indexName, IndexParam.IndexType.HNSW, metric, extraParams);
    }

    static IndexParam bm25Index(String field, String indexName, Map<String, Object> extraParams) {
        return indexParam(field, indexName, IndexParam.IndexType.SPARSE_INVERTED_INDEX,
                IndexParam.MetricType.BM25, extraParams);
    }

    static CreateIndexReq createIndexReq(String collection, IndexParam... params) {
        return createIndexReq(collection, Arrays.asList(params));
    }

    static CreateIndexReq createIndexReq(String collection, List<IndexParam> params) {
        return CreateIndexReq.builder().collectionName(collection).indexParams(params).build();
    }

    static AnnSearchReq annSearch(String field, List<BaseVector> vectors, int limit, String filter) {
        AnnSearchReq.AnnSearchReqBuilder builder = AnnSearchReq.builder()
                .vectorFieldName(field)
                .vectors(vectors)
                .limit(limit);
        if (filter != null) {
            builder.filter(filter);
        }
        return builder.build();
    }

    static AnnSearchReq annSearch(
            String field, IndexParam.MetricType metric, BaseVector vector, int limit) {
        return AnnSearchReq.builder()
                .vectorFieldName(field)
                .metricType(metric)
                .vectors(Collections.singletonList(vector))
                .limit(limit)
                .build();
    }

    static HybridSearchReq denseTextRrfHybrid(
            String collection, String denseField, String textField, String queryText, int limit) {
        return HybridSearchReq.builder()
                .collectionName(collection)
                .searchRequests(Arrays.asList(
                        annSearch(denseField, IndexParam.MetricType.L2,
                                new FloatVec(Arrays.asList(1F, 0F)), limit),
                        annSearch(textField, IndexParam.MetricType.BM25,
                                new EmbeddedText(queryText), limit)))
                .ranker(RRFRanker.builder().k(60).build())
                .limit(limit)
                .build();
    }

    static HybridSearchReq rrfHybrid(
            String collection, List<AnnSearchReq> routes, int limit, List<String> outFields) {
        HybridSearchReq.HybridSearchReqBuilder builder = HybridSearchReq.builder()
                .collectionName(collection)
                .consistencyLevel(ConsistencyLevel.STRONG)
                .searchRequests(routes)
                .ranker(RRFRanker.builder().k(60).build())
                .limit(limit);
        if (outFields != null) {
            builder.outFields(outFields);
        }
        return builder.build();
    }

    static HybridSearchReq weightedHybrid(
            String collection, List<AnnSearchReq> routes, List<Float> weights, int limit) {
        return HybridSearchReq.builder()
                .collectionName(collection)
                .consistencyLevel(ConsistencyLevel.STRONG)
                .searchRequests(routes)
                .ranker(WeightedRanker.builder().weights(weights).build())
                .limit(limit)
                .build();
    }

    static SearchReq singleVectorSearch(String collection, String field, BaseVector vector, int limit) {
        return SearchReq.builder()
                .collectionName(collection)
                .annsField(field)
                .data(Collections.singletonList(vector))
                .limit(limit)
                .build();
    }

    static void load(OpenGaussMilvusClient client, String collection) {
        client.loadCollection(LoadCollectionReq.builder().collectionName(collection).build());
    }

    static void release(OpenGaussMilvusClient client, String collection) {
        client.releaseCollection(ReleaseCollectionReq.builder().collectionName(collection).build());
    }
}
