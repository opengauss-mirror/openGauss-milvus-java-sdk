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

package org.opengauss.milvus.ranking;

import com.google.gson.JsonElement;
import com.google.gson.JsonParser;

import io.milvus.common.clientenum.FunctionType;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.vector.request.FunctionScore;
import io.milvus.v2.service.vector.request.HybridSearchReq;
import io.milvus.v2.service.vector.request.ranker.RRFRanker;
import io.milvus.v2.service.vector.request.ranker.WeightedRanker;

import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.vector.Metric;

import java.lang.reflect.Field;
import java.math.BigDecimal;
import java.math.MathContext;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

/**
 * Compiles supported official rankers using the explicitly validated Milvus3.0.2 score semantics.
 *
 * @since 0.1.0
 */
public final class RankerSpec {
    // SDK 3.0.12 typed ranker getters write derived params and override the parent functionType getter.
    private static final Field RAW_PARAMS = rankerField("params");
    private static final MathContext PRECISION = MathContext.DECIMAL128;
    private static final BigDecimal TWO = new BigDecimal("2");
    private static final BigDecimal HALF = new BigDecimal("0.5");
    private static final BigDecimal PI = BigDecimal.valueOf(Math.PI);

    private final Definition definition;
    private final List<Metric> metrics;
    private final boolean isMixed;
    private final boolean isDescending;

    private RankerSpec(Definition definition, List<Metric> metrics) {
        this.definition = definition;
        this.metrics = new ArrayList<>(metrics);
        boolean hasDistance = false;
        boolean hasSimilarity = false;
        for (Metric metric : metrics) {
            Checks.require(metric != null, "Hybrid routes require resolved metrics");
            hasSimilarity |= isSimilarity(metric);
            hasDistance |= !isSimilarity(metric);
        }
        isMixed = hasDistance && hasSimilarity;
        isDescending = definition.isRrf || definition.isNormalized || isMixed || !hasDistance;
    }

    /**
     * Copies and validates the selected ranking form without calling mutating ranker getters.
     *
     * @param request the caller-owned hybrid request
     * @param metrics independently resolved route metrics in request order
     * @return an immutable ranking plan
     */
    public static RankerSpec from(HybridSearchReq request, List<Metric> metrics) {
        Checks.require(
                metrics != null && !metrics.isEmpty() && metrics.size() <= 4,
                "Hybrid ranking supports 1..4 routes");
        Checks.require(
                request.getRanker() == null || request.getFunctionScore() == null,
                "Set either ranker or functionScore");
        CreateCollectionReq.Function selected = request.getRanker();
        if (request.getFunctionScore() != null) {
            selected = fromScore(request.getFunctionScore());
        }
        Definition definition =
                selected == null ? new Definition() : parse(selected, metrics.size());
        return new RankerSpec(definition, metrics);
    }

    private static CreateCollectionReq.Function fromScore(FunctionScore score) {
        Checks.require(score.getClass() == FunctionScore.class, "Custom FunctionScore subclasses are unsupported");
        Checks.require(
                score.getParams() == null || score.getParams().isEmpty(),
                "FunctionScore parameters are not supported");
        Checks.require(
                score.getFunctions() != null
                        && score.getFunctions().size() == 1
                        && score.getFunctions().get(0) != null,
                "FunctionScore requires exactly one supported ranker");
        return score.getFunctions().get(0);
    }

    private static Definition parse(CreateCollectionReq.Function selected, int routes) {
        Definition result = new Definition();
        if (selected instanceof RRFRanker && selected.getClass() == RRFRanker.class) {
            RRFRanker ranker = (RRFRanker) selected;
            checkParent(ranker);
            result.k = number(Integer.toString(ranker.getK()));
            checkTypedParams(ranker);
        } else if (selected instanceof WeightedRanker && selected.getClass() == WeightedRanker.class) {
            WeightedRanker ranker = (WeightedRanker) selected;
            checkParent(ranker);
            result.isRrf = false;
            List<Float> values = ranker.getWeights();
            result.weights = typedWeights(values, routes);
            checkTypedParams(ranker);
        } else {
            parseFunction(selected, result, routes);
        }
        Checks.require(result.k > 0D && result.k < 16384D, "RRF k must be finite and in (0,16384)");
        return result;
    }

    private static void checkTypedParams(CreateCollectionReq.Function ranker) {
        Map<?, ?> raw = rawParams(ranker);
        for (Object key : raw.keySet()) {
            Checks.require("strategy".equals(key) || "params".equals(key),
                    "Unsupported typed ranker parameter");
        }
    }

    private static Map<?, ?> rawParams(CreateCollectionReq.Function ranker) {
        Object value = rankerFieldValue(RAW_PARAMS, ranker);
        if (value == null) {
            return Collections.emptyMap();
        }
        Checks.require(value instanceof Map<?, ?>, "Invalid typed ranker parameters");
        return (Map<?, ?>) value;
    }

    private static void checkParent(CreateCollectionReq.Function ranker) {
        CreateCollectionReq.Function baseline = CreateCollectionReq.Function.builder().build();
        Checks.require(java.util.Objects.equals(ranker.getName(), baseline.getName())
                        && java.util.Objects.equals(ranker.getId(), baseline.getId())
                        && java.util.Objects.equals(ranker.getDescription(), baseline.getDescription()),
                "Unsupported ranker name, id or fields");
        Checks.require(java.util.Objects.equals(ranker.getInputFieldIds(), baseline.getInputFieldIds())
                        && java.util.Objects.equals(ranker.getOutputFieldIds(), baseline.getOutputFieldIds())
                        && java.util.Objects.equals(ranker.getInputFieldNames(), baseline.getInputFieldNames())
                        && java.util.Objects.equals(ranker.getOutputFieldNames(), baseline.getOutputFieldNames()),
                "Unsupported ranker name, id or fields");
    }

    private static Field rankerField(String name) {
        try {
            Field field = CreateCollectionReq.Function.class.getDeclaredField(name);
            field.setAccessible(true);
            return field;
        } catch (ReflectiveOperationException failure) {
            throw new IllegalStateException("Pinned official ranker fields are unavailable", failure);
        }
    }

    private static Object rankerFieldValue(Field field, CreateCollectionReq.Function ranker) {
        try {
            return field.get(ranker);
        } catch (IllegalAccessException failure) {
            throw new IllegalStateException("Pinned official ranker fields are unavailable", failure);
        }
    }

    private static void parseFunction(
            CreateCollectionReq.Function function, Definition result, int routes) {
        Checks.require(
                function.getClass() == CreateCollectionReq.Function.class
                        && function.getFunctionType() == FunctionType.RERANK,
                "Only RRF and Weighted rerank functions are supported");
        checkParent(function);
        Map<String, String> params = function.getParams();
        Checks.require(params != null, "Rerank function parameters are required");
        String strategy = params.get("reranker");
        Checks.require(
                "rrf".equals(strategy) || "weighted".equals(strategy), "Unsupported reranker");
        result.isRrf = "rrf".equals(strategy);
        List<String> allowed =
                result.isRrf
                        ? Arrays.asList("reranker", "k")
                        : Arrays.asList("reranker", "weights", "norm_score");
        Checks.require(
                allowed.containsAll(params.keySet()), "Unsupported rerank function parameter");
        if (result.isRrf) {
            result.k = params.containsKey("k") ? number(params.get("k")) : 60D;
        } else {
            result.weights = weights(parseJson(params.get("weights")), routes);
            String normalized = params.get("norm_score");
            Checks.require(
                    normalized == null || normalized.equals("true") || normalized.equals("false"),
                    "norm_score requires true or false");
            result.isNormalized = normalized == null || "true".equals(normalized);
        }
    }

    private static JsonElement parseJson(String value) {
        Checks.require(
                value != null && value.length() <= 4096, "Ranker JSON is missing or too large");
        try {
            return JsonParser.parseString(value);
        } catch (com.google.gson.JsonParseException failure) {
            throw invalid("Invalid ranker JSON");
        }
    }

    private static double number(String value) {
        Checks.require(value != null && value.length() <= 128, "Ranker requires a finite number");
        double result = Checks.decimal(value, "Ranker requires a finite number").doubleValue();
        Checks.require(Double.isFinite(result), "Ranker requires a finite number");
        return result;
    }

    private static List<Double> typedWeights(List<Float> values, int count) {
        Checks.require(
                values != null && values.size() == count,
                "One finite weight is required for each route");
        List<Double> result = new ArrayList<>(count);
        for (Float value : values) {
            Checks.require(
                    value != null && Float.isFinite(value), "Weights require finite numbers");
            result.add(weight(value.toString()));
        }
        return result;
    }

    private static List<Double> weights(JsonElement values, int count) {
        Checks.require(
                values != null && values.isJsonArray() && values.getAsJsonArray().size() == count,
                "One finite weight is required for each route");
        List<Double> result = new ArrayList<>();
        for (JsonElement value : values.getAsJsonArray()) {
            Checks.require(
                    value.isJsonPrimitive() && value.getAsJsonPrimitive().isNumber(),
                    "Weights require finite JSON numbers");
            result.add(weight(value.getAsString()));
        }
        return result;
    }

    private static double weight(String value) {
        double result = number(value);
        Checks.require(result >= 0D && result <= 1D, "Weights must be in [0,1]");
        return result;
    }

    /**
     * Reports the final score direction, including raw distance-only Weighted ranking.
     *
     * @return true when larger fused scores sort first
     */
    public boolean isDescending() {
        return isDescending;
    }

    /**
     * Computes one route's contribution without normalizing weights by their sum.
     *
     * @param route the zero-based route position
     * @param position the one-based candidate rank
     * @param score the route's finite public score
     * @return its finite contribution to the logical primary key
     */
    public double contribution(int route, int position, float score) {
        Checks.require(
                route >= 0
                        && route < metrics.size()
                        && position >= 1
                        && position <= 16384
                        && Float.isFinite(score),
                "Invalid hybrid candidate score or position");
        if (definition.isRrf) {
            return BigDecimal.ONE
                    .divide(
                            BigDecimal.valueOf(definition.k).add(BigDecimal.valueOf(position)),
                            PRECISION)
                    .doubleValue();
        }
        Metric metric = metrics.get(route);
        double value = routeValue(score, metric);
        return BigDecimal.valueOf(value)
                .multiply(BigDecimal.valueOf(definition.weights.get(route)), PRECISION)
                .doubleValue();
    }

    private double routeValue(float score, Metric metric) {
        if (definition.isNormalized) {
            return normalized(score, metric);
        }
        if (isMixed && !isSimilarity(metric)) {
            return normalized(score, Metric.L2);
        }
        return score;
    }

    private static double normalized(double value, Metric metric) {
        BigDecimal score = BigDecimal.valueOf(value);
        if (metric == Metric.COSINE) {
            return BigDecimal.ONE.add(score).multiply(HALF).doubleValue();
        }
        BigDecimal angle = BigDecimal.valueOf(Math.atan(value)).divide(PI, PRECISION);
        if (metric == Metric.IP) {
            return HALF.add(angle).doubleValue();
        }
        if (metric == Metric.BM25) {
            return TWO.multiply(angle).doubleValue();
        }
        return BigDecimal.ONE.subtract(TWO.multiply(angle)).doubleValue();
    }

    private static boolean isSimilarity(Metric metric) {
        return metric == Metric.IP || metric == Metric.COSINE || metric == Metric.BM25;
    }

    private static OpenGaussMilvusException invalid(String message) {
        return new OpenGaussMilvusException(
                io.milvus.v2.exception.ErrorCode.INVALID_PARAMS, message, null, "not_started");
    }

    private static final class Definition {
        private boolean isRrf = true;
        private boolean isNormalized = true;
        private double k = 60D;
        private List<Double> weights = Collections.emptyList();
    }
}
