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

import java.util.Arrays;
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
    private static final Gson REGISTRATION_JSON = new Gson();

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
        if (result.isBm25()) {
            result.parameters = Collections.emptyMap();
            result.bm25Parameters = Bm25Options.normalize(request.getExtraParams());
            result.executionMode = "BM25";
        } else {
            Map<String, ?> provided = request.getExtraParams();
            if (result.indexType == IndexParam.IndexType.AUTOINDEX) {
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
            result.physicalName =
                    "_og_mj_idx_" + java.util.UUID.randomUUID().toString().replace("-", "");
        }
        if (!result.isPhysical()
                && fieldType == DataType.SparseFloatVector) {
            result.executionMode = "SPARSE_EXACT";
        }
        result.validate(collection, field);
        if (result.isPhysical() && !result.isBm25()) {
            PhysicalIndex.validateDimension(field);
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

    private void prepareRegistration(CollectionDefinition collection) {
        FieldDefinition field = collection.field(fieldName);
        if (indexType == null) {
            indexType =
                    field.getType() == DataType.BinaryVector
                            ? IndexParam.IndexType.BIN_FLAT
                            : field.getType() == DataType.SparseFloatVector
                                    ? IndexParam.IndexType.SPARSE_INVERTED_INDEX
                                    : IndexParam.IndexType.FLAT;
        }
        resolvedIndexType = resolve(field.getType());
        if (isBm25()) {
            Checks.require(
                    parameters == null || parameters.isEmpty(), "Unexpected BM25 ANN parameters");
            bm25Parameters = Bm25Options.normalize(bm25Parameters);
            parameters = Collections.emptyMap();
        } else {
            parameters = AnnOptions.normalize(resolvedIndexType, parameters);
        }
        if (!isBm25() && field.getType() == DataType.SparseFloatVector && !isPhysical()
                && sparseBuildDropRatio == null) {
            sparseBuildDropRatio = 0D;
        }
        validate(collection, field);
    }

    private static double sparseDropRatio(Map<String, ?> supplied) {
        if (supplied == null || supplied.isEmpty()) {
            return 0D;
        }
        Checks.require(supplied.size() == 1 && supplied.containsKey("drop_ratio_build"),
                "Sparse indexes accept only drop_ratio_build");
        java.math.BigDecimal value = Checks.decimal(supplied.get("drop_ratio_build"),
                "drop_ratio_build requires a finite number");
        Checks.require(value.signum() >= 0 && value.compareTo(java.math.BigDecimal.ONE) < 0,
                "drop_ratio_build must be in [0,1)");
        return value.doubleValue();
    }

    private void validate(CollectionDefinition collection, FieldDefinition field) {
        boolean isSparseExact = !isBm25() && field.getType() == DataType.SparseFloatVector && !isPhysical();
        Checks.require(isSparseExact || sparseBuildDropRatio == null,
                "drop_ratio_build requires an ordinary sparse index");
        if (isSparseExact) {
            Checks.require(sparseBuildDropRatio != null && Double.isFinite(sparseBuildDropRatio)
                            && sparseBuildDropRatio >= 0 && sparseBuildDropRatio < 1,
                    "drop_ratio_build must be in [0,1)");
        }
        Checks.fieldReference(indexName);
        Checks.require(field.isVector(), "Indexes require a supported vector field");
        if (isBm25()) {
            validateBm25(collection, field);
        } else {
            Checks.require(
                    !field.isFunctionOutput(), "Generated sparse output requires BM25 indexing");
            Checks.require(
                    indexType != IndexParam.IndexType.AUTOINDEX || parameters.equals(autoParameters()),
                    "Invalid persisted AUTOINDEX build parameters");
            Checks.require(
                    bm25Parameters == null || bm25Parameters.isEmpty(),
                    "BM25 coefficients require a BM25 index");
            validateType(field.getType());
            validateMetric(field.getType());
        }
        if (isPhysical()) {
            Checks.require(
                    physicalName != null && physicalName.matches("_og_mj_idx_[a-f0-9]{32}"),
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
            IndexDefinition[] definitions = REGISTRATION_JSON.fromJson(value, IndexDefinition[].class);
            Checks.require(definitions != null, "Unsupported persisted index format");
            List<IndexDefinition> result = Arrays.asList(definitions);
            validateSize(result, collection);
            for (IndexDefinition index : result) {
                Checks.require(index != null, "Missing persisted index");
                index.prepareRegistration(collection);
            }
            return new java.util.ArrayList<>(result);
        } catch (com.google.gson.JsonParseException failure) {
            Checks.require(false, "Invalid persisted index metadata");
            throw new IllegalStateException("Invalid index");
        }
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
        return REGISTRATION_JSON.toJson(indexes);
    }

    static void validateSize(List<IndexDefinition> indexes, CollectionDefinition collection) {
        Checks.require(indexes != null && indexes.size() <= 4
                        && (indexes.size() <= 1 || collection.hasMultipleVectors()),
                "Unsupported persisted index format");
    }

    IndexDefinition forRegistration(CollectionDefinition collection) {
        FieldDefinition field = collection.field(fieldName);
        // An AUTO registration's resolved algorithm and normalized build options are paired.
        Checks.require(resolve(field.getType()) == resolvedIndexType,
                "Invalid persisted AUTOINDEX build parameters");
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
                && parameters.equals(other.parameters)
                && java.util.Objects.equals(sparseBuildDropRatio, other.sparseBuildDropRatio)
                && getBm25Parameters().equals(other.getBm25Parameters());
    }
}
