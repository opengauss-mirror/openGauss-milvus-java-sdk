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

package org.opengauss.milvus.index;

import com.google.gson.Gson;

import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;

import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.FieldDefinition;

import com.google.gson.JsonObject;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * Persisted vector index contract; explicit algorithms distinguish exact SQL from physical ANN.
 *
 * @since 0.1.0
 */
public final class IndexDefinition {
    private static final Gson REGISTRATION_JSON = new com.google.gson.GsonBuilder().serializeNulls().create();
    private int fieldId;
    private String marker;

    private String fieldName;
    private String indexName;
    private IndexParam.MetricType metric;
    private String executionMode;
    private IndexParam.IndexType indexType;
    private transient IndexParam.IndexType resolvedIndexType;
    private String physicalName;
    private java.util.Map<String, Integer> parameters;
    private java.util.Map<String, Double> bm25Parameters;
    private Double sparseBuildDropRatio;

    private IndexDefinition() {}

    /**
     * Validates a supported official index request against the persisted collection.
     *
     * @param request the official request and its explicitly supported options
     * @param collection the validated persistent collection definition
     * @return the validated vector index definition
     */
    public static IndexDefinition from(IndexParam request, CollectionDefinition collection) {
        return from(request, collection, null);
    }

    static IndexDefinition forRegistration(IndexParam request, CollectionDefinition collection, IndexDefinition old) {
        if (old == null || old.indexType != IndexParam.IndexType.AUTOINDEX || !old.isPhysical()
                || old.isBm25() || request.getIndexType() != old.indexType) {
            return from(request, collection);
        }
        IndexDefinition replay = from(request, collection, old.executionMode);
        if (request.getExtraParams() != null && !request.getExtraParams().isEmpty()) {
            Checks.require(old.parameters.equals(replay.parameters), "Incompatible AUTOINDEX build parameters");
        }
        return replay;
    }

    private static IndexDefinition from(IndexParam request, CollectionDefinition collection, String storedMode) {
        Checks.require(request != null, "Index parameters are required");
        Checks.require(request != null && request.getClass() == IndexParam.class,
                "Custom IndexParam subclasses are unsupported");
        IndexDefinition result = new IndexDefinition();
        result.fieldName = request.getFieldName();
        result.indexName =
                request.getIndexName() == null || request.getIndexName().isEmpty()
                        ? request.getFieldName()
                        : request.getIndexName();
        result.metric = request.getMetricType();
        Checks.require(request.getIndexType() != null, "An explicit index type is required");
        result.indexType = request.getIndexType();
        FieldDefinition field = collection.field(result.fieldName);
        DataType fieldType = field.getType();
        result.resolvedIndexType = result.resolve(fieldType);
        if (storedMode != null && result.indexType == IndexParam.IndexType.AUTOINDEX
                && fieldType != DataType.SparseFloatVector) {
            result.resolvedIndexType = IndexParam.IndexType.valueOf(storedMode);
            Checks.require(result.isPhysical(), "AUTOINDEX requires a physical dense or binary index");
        }
        result.executionMode = result.resolvedIndexType.name();
        result.fieldId = field.getFieldId();
        if (result.isBm25()) {
            result.parameters = Collections.emptyMap();
            result.bm25Parameters = Bm25Options.normalize(request.getExtraParams());
            result.executionMode = "BM25";
        } else {
            Map<String, ?> provided = request.getExtraParams();
            if (storedMode == null && result.indexType == IndexParam.IndexType.AUTOINDEX
                    && fieldType != DataType.SparseFloatVector) {
                Checks.require(
                        provided == null || provided.isEmpty(),
                        "AUTOINDEX selects its own build parameters");
                provided = result.autoParameters();
            }
            if (fieldType == DataType.SparseFloatVector && !result.isPhysical()) {
                result.sparseBuildDropRatio = sparseDropRatio(provided);
                result.parameters = Collections.emptyMap();
            } else {
                result.parameters = AnnOptions.normalize(result.resolvedIndexType, provided);
            }
        }
        if (result.isPhysical()) {
            result.physicalName = result.physical(collection);
            result.marker = "og_milvus:v1:ann:" + collection.getTableName().substring(9) + ":" + result.fieldId;
        }
        if (!result.isPhysical()
                && fieldType == DataType.SparseFloatVector) {
            result.executionMode = "SPARSE_EXACT";
        }
        result.validate(collection, field);
        if (result.isPhysical() && !result.isBm25()) {
            PhysicalIndex.validateDimension(field, result.getResolvedIndexType());
        }
        return result;
    }

    private IndexParam.IndexType resolve(DataType type) {
        if (indexType != IndexParam.IndexType.AUTOINDEX) {
            return indexType;
        }
        if (type == DataType.BinaryVector) {
            return IndexParam.IndexType.BIN_IVF_FLAT;
        }
        if (type == DataType.SparseFloatVector) {
            return IndexParam.IndexType.SPARSE_INVERTED_INDEX;
        }
        return IndexParam.IndexType.HNSW;
    }

    private Map<String, Integer> autoParameters() {
        if (resolvedIndexType == IndexParam.IndexType.BIN_IVF_FLAT) {
            return Collections.singletonMap("nlist", 100);
        }
        if (resolvedIndexType == IndexParam.IndexType.HNSW) {
            Map<String, Integer> defaults = new LinkedHashMap<>();
            defaults.put("M", 16);
            defaults.put("efConstruction", 128);
            return defaults;
        }
        return Collections.emptyMap();
    }

    private String physical(CollectionDefinition collection) {
        if (isBm25()) {
            return collection.getTableName() + "_bm25_idx";
        }
        try {
            String input = collection.getTableName() + (char) 0 + fieldId + (char) 0 + indexName;
            byte[] hash = java.security.MessageDigest.getInstance("SHA-256")
                    .digest(input.getBytes(java.nio.charset.StandardCharsets.UTF_8));
            StringBuilder result = new StringBuilder("_og_idx_");
            for (int i = 0; i < 20; i++) {
                result.append(String.format(java.util.Locale.ROOT, "%02x", hash[i]));
            }
            return result.toString();
        } catch (java.security.NoSuchAlgorithmException failure) {
            throw new IllegalStateException(failure);
        }
    }

    String marker() {
        return marker;
    }

    private static double sparseDropRatio(Map<String, ?> supplied) {
        if (supplied == null || supplied.isEmpty()) {
            return 0D;
        }
        Checks.require(supplied.size() == 1 && supplied.containsKey("drop_ratio_build"),
                "Sparse indexes accept only drop_ratio_build");
        java.math.BigDecimal value = Checks.decimal(supplied.get("drop_ratio_build"),
                "drop_ratio_build requires a finite number");
        Checks.require(value.signum() == 0,
                "SPARSE_EXACT requires drop_ratio_build=0");
        return value.doubleValue();
    }

    private void validate(CollectionDefinition collection, FieldDefinition field) {
        boolean isSparseExact = !isBm25() && field.getType() == DataType.SparseFloatVector && !isPhysical();
        Checks.require(isSparseExact || sparseBuildDropRatio == null,
                "drop_ratio_build requires an ordinary sparse index");
        if (isSparseExact) {
            Checks.require(sparseBuildDropRatio != null && sparseBuildDropRatio == 0D,
                    "SPARSE_EXACT requires drop_ratio_build=0");
        }
        Checks.fieldReference(indexName);
        Checks.require(field.isVector(), "Indexes require a supported vector field");
        if (isBm25()) {
            validateBm25(collection, field);
        } else {
            Checks.require(
                    !field.isFunctionOutput(), "Generated sparse output requires BM25 indexing");
            Checks.require(
                    bm25Parameters == null || bm25Parameters.isEmpty(),
                    "BM25 coefficients require a BM25 index");
            validateType(field.getType());
            validateMetric(field.getType());
        }
        if (isPhysical()) {
            Checks.require(
                    physical(collection).equals(physicalName),
                    "Invalid physical index identity");
        } else {
            Checks.require(
                    physicalName == null, "Exact indexes cannot own a physical ANN identity");
        }
    }

    private void validateBm25(CollectionDefinition collection, FieldDefinition field) {
        Checks.require(
                collection.bm25().isPresent()
                        && field.isFunctionOutput()
                        && collection.bm25().get().getOutputName().equals(fieldName)
                        && resolvedIndexType == IndexParam.IndexType.SPARSE_INVERTED_INDEX
                        && "BM25".equals(executionMode),
                "BM25 requires its generated output and SPARSE_INVERTED_INDEX or AUTOINDEX");
    }

    private void validateType(DataType type) {
        boolean isHnsw = resolvedIndexType == IndexParam.IndexType.HNSW;
        boolean isIvf = resolvedIndexType == IndexParam.IndexType.IVF_FLAT;
        boolean isBinaryIvf = resolvedIndexType == IndexParam.IndexType.BIN_IVF_FLAT;
        if (type == DataType.SparseFloatVector) {
            Checks.require(
                    ((resolvedIndexType == IndexParam.IndexType.SPARSE_INVERTED_INDEX
                                            || resolvedIndexType == IndexParam.IndexType.SPARSE_WAND)
                                    && "SPARSE_EXACT".equals(executionMode)),
                    "Sparse requires SPARSE_INVERTED_INDEX, SPARSE_WAND or AUTOINDEX");
        } else if (type == DataType.BinaryVector) {
            Checks.require(
                    isBinaryIvf || resolvedIndexType == IndexParam.IndexType.BIN_FLAT,
                    "Binary requires BIN_IVF_FLAT or BIN_FLAT");
        } else {
            Checks.require(
                    isHnsw || isIvf || resolvedIndexType == IndexParam.IndexType.FLAT,
                    "Dense requires HNSW, IVF_FLAT or FLAT");
        }
    }

    private void validateMetric(DataType type) {
        if (type == DataType.SparseFloatVector) {
            Checks.require(metric == IndexParam.MetricType.IP, "Sparse requires IP");
        } else if (type == DataType.BinaryVector) {
            Checks.require(
                    metric == IndexParam.MetricType.HAMMING
                            || (metric == IndexParam.MetricType.JACCARD
                                    && resolvedIndexType == IndexParam.IndexType.BIN_FLAT),
                    "Binary requires HAMMING; JACCARD supports BIN_FLAT");
        } else {
            Checks.require(
                    metric == IndexParam.MetricType.L2
                            || metric == IndexParam.MetricType.IP
                            || metric == IndexParam.MetricType.COSINE,
                    "Dense requires L2, IP or COSINE");
        }
    }

    /**
     * Decodes and validates the optional persisted single-vector index.
     *
     * @param value the value to validate or convert
     * @param collection the validated persistent collection definition
     * @return the decoded result described above
     */
    public static Optional<IndexDefinition> decode(String value, CollectionDefinition collection) {
        java.util.List<IndexDefinition> definitions = decodeAll(value, collection);
        Checks.require(definitions.size() <= 1, "Use field-aware selection for multiple indexes");
        return definitions.isEmpty() ? Optional.empty() : Optional.of(definitions.get(0));
    }

    /**
     * Decodes all per-field registrations without adopting arbitrary backend structures.
     *
     * @param value the persisted index JSON array
     * @param collection the validated owning collection
     * @return independently validated index definitions
     */
    public static java.util.List<IndexDefinition> decodeAll(
            String value, CollectionDefinition collection) {
        try {
            Checks.catalogKeys(value);
            JsonObject records = REGISTRATION_JSON.fromJson(value, JsonObject.class);
            List<IndexDefinition> result = new java.util.ArrayList<>();
            for (String id : records.keySet()) {
                FieldDefinition field = collection.fields().stream()
                        .filter(item -> Integer.toString(item.getFieldId()).equals(id))
                        .findFirst().orElseThrow(IllegalArgumentException::new);
                result.add(readIndex(records.getAsJsonObject(id), collection, field));
            }
            validateSize(result, collection);
            return result;
        } catch (com.google.gson.JsonParseException | IllegalArgumentException | IllegalStateException
                | NullPointerException | ClassCastException failure) {
            Checks.require(false, "Invalid persisted index metadata");
            throw new IllegalStateException("Invalid index");
        }
    }

    private static IndexDefinition readIndex(JsonObject record, CollectionDefinition collection,
            FieldDefinition field) {
        IndexParam.IndexType type = IndexParam.IndexType.valueOf(record.get("indexType").getAsString());
        Map<String, Object> params = new LinkedHashMap<>();
        record.getAsJsonObject("params").entrySet().forEach(entry -> {
            Checks.require(entry.getValue().getAsJsonPrimitive().isNumber(), "Numeric index parameters required");
            params.put(entry.getKey(), entry.getValue().getAsBigDecimal());
        });
        IndexParam.MetricType metric = IndexParam.MetricType.valueOf(record.get("metricType").getAsString());
        if ("SPARSE_EXACT".equals(record.get("executionMode").getAsString())) {
            Checks.require(!params.isEmpty(), "Missing sparse build parameters");
        }
        IndexDefinition index = from(IndexParam.builder().fieldName(field.getName())
                .indexName(record.get("indexName").getAsString()).metricType(metric).indexType(type)
                .extraParams(params).build(), collection, record.get("executionMode").getAsString());
        Checks.require(index.record().equals(record), "Invalid persisted index configuration");
        return index;
    }

    private JsonObject record() {
        JsonObject record = new JsonObject();
        record.addProperty("indexName", indexName);
        record.addProperty("indexType", indexType.name());
        record.addProperty("metricType", metric.name());
        record.addProperty("executionMode", executionMode);
        record.addProperty("physicalName", physicalName);
        record.add("params", REGISTRATION_JSON.toJsonTree(isBm25() ? bm25Parameters :
                sparseBuildDropRatio == null ? parameters : Collections.singletonMap("drop_ratio_build",
                        sparseBuildDropRatio)));
        return record;
    }

    /**
     * Serializes only the adapter's own index metadata.
     *
     * @return the single-index metadata as a JSON array
     */
    public String encode() {
        return encodeAll(Collections.singletonList(this));
    }

    static String encodeAll(List<IndexDefinition> indexes) {
        JsonObject records = new JsonObject();
        for (IndexDefinition index : indexes) {
            records.add(Integer.toString(index.fieldId), index.record());
        }
        return records.toString();
    }

    static void validateSize(List<IndexDefinition> indexes, CollectionDefinition collection) {
        Checks.require(indexes != null && indexes.size() <= collection.fields().size()
                        && (indexes.size() <= 1 || collection.hasMultipleVectors()),
                "Unsupported persisted index format");
    }

    IndexDefinition forRegistration(CollectionDefinition collection) {
        FieldDefinition field = collection.field(fieldName);
        validate(collection, field);
        return this;
    }

    /**
     * Returns the configured vector field.
     *
     * @return the configured vector field
     */
    public String getFieldName() {
        return fieldName;
    }

    /**
     * Returns the logical index name.
     *
     * @return the logical index name
     */
    public String getIndexName() {
        return indexName;
    }

    /**
     * Returns the public distance metric.
     *
     * @return the public distance metric
     */
    public IndexParam.MetricType getMetric() {
        return metric;
    }

    /**
     * Returns the explicit public algorithm, including inferred legacy exact registrations.
     *
     * @return the public algorithm
     */
    public IndexParam.IndexType getIndexType() {
        return indexType;
    }

    /**
     * Returns the backend algorithm selected for the declared public index.
     *
     * @return the concrete index algorithm used for DDL and search tuning
     */
    public IndexParam.IndexType getResolvedIndexType() {
        return resolvedIndexType;
    }

    /**
     * Identifies a real database ANN or BM25 structure rather than an exact registration.
     *
     * @return whether this contract owns physical index storage
     */
    public boolean isPhysical() {
        return isBm25()
                || resolvedIndexType == IndexParam.IndexType.HNSW
                || resolvedIndexType == IndexParam.IndexType.IVF_FLAT
                || resolvedIndexType == IndexParam.IndexType.BIN_IVF_FLAT;
    }

    /**
     * Distinguishes a native text index from ordinary sparse-vector IP execution.
     *
     * @return whether the public metric and execution route are BM25
     */
    public boolean isBm25() {
        return metric == IndexParam.MetricType.BM25;
    }

    /**
     * Returns independent normalized native BM25 coefficients.
     *
     * @return supported coefficients, or empty for other index types
     */
    public java.util.Map<String, Double> getBm25Parameters() {
        return bm25Parameters == null
                ? Collections.emptyMap()
                : new java.util.LinkedHashMap<>(bm25Parameters);
    }

    /**
     * Returns the validated internal index identity.
     *
     * @return the opaque physical name
     */
    public String getPhysicalName() {
        return physicalName;
    }

    /**
     * Returns an independent copy of normalized build parameters.
     *
     * @return public parameter names and exact integer values
     */
    public java.util.Map<String, Integer> getParameters() {
        return new java.util.LinkedHashMap<>(parameters);
    }

    /**
     * Returns the ordinary sparse build ratio; exact SQL retains every entry.
     *
     * @return the logical ratio, or null for other index families
     */
    public Double getSparseBuildDropRatio() {
        return sparseBuildDropRatio;
    }

    /**
     * Compares logical configuration independently of randomly allocated SQL identities.
     *
     * @param other the requested or persisted validated contract
     * @return whether rebuilding would preserve the same public configuration
     */
    public boolean sameConfiguration(IndexDefinition other) {
        return fieldName.equals(other.fieldName)
                && indexName.equals(other.indexName)
                && metric == other.metric
                && indexType == other.indexType
                // Physical AUTO settings belong to the registered index, not the replay request.
                && (parameters.equals(other.parameters)
                        || (indexType == IndexParam.IndexType.AUTOINDEX && isPhysical() && other.isPhysical()))
                && java.util.Objects.equals(sparseBuildDropRatio, other.sparseBuildDropRatio)
                && getBm25Parameters().equals(other.getBm25Parameters());
    }
}
