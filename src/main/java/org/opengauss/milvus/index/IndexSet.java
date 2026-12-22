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

import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.CreateCollectionReq;

import org.opengauss.milvus.connection.SqlContext;
import org.opengauss.milvus.metadata.PersistentCatalog;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.FieldDefinition;

import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Optional;
import java.util.Set;

/**
 * Owns one index per declared vector field and rejects ambiguous selectors.
 *
 * @since 0.1.0
 */
public final class IndexSet {
    private final List<IndexDefinition> indexes;

    private IndexSet(List<IndexDefinition> indexes) {
        this.indexes = indexes;
        Set<String> fields = new HashSet<>();
        Set<String> names = new HashSet<>();
        for (IndexDefinition index : indexes) {
            Checks.require(
                    fields.add(index.getFieldName()),
                    "Only one index per vector field is supported");
            Checks.require(
                    names.add(index.getIndexName()),
                    "Index names must be unique within a collection");
        }
    }

    /**
     * Decodes registrations under their versioned collection protocol.
     *
     * @param value the persisted index JSON array
     * @param collection the validated owning collection
     * @return independent validated registrations
     */
    public static IndexSet decode(String value, CollectionDefinition collection) {
        return new IndexSet(IndexDefinition.decodeAll(value, collection));
    }

    /**
     * Validates a candidate batch without mutating caller-owned metadata.
     *
     * @param indexes the candidate index definitions
     * @param collection the validated owning collection
     * @return an independently owned list of validated registrations
     */
    public static IndexSet of(List<IndexDefinition> indexes, CollectionDefinition collection) {
        IndexDefinition.validateSize(indexes, collection);
        List<IndexDefinition> copies = new ArrayList<>(indexes.size());
        for (IndexDefinition index : indexes) {
            Checks.require(index != null, "Missing persisted index");
            copies.add(index.forRegistration(collection));
        }
        return new IndexSet(copies);
    }

    /**
     * Validates a new public index batch before executing any physical DDL.
     *
     * @param requests the caller-owned index configurations
     * @param collection the validated owning collection
     * @return independent normalized configurations
     */
    public static IndexSet requested(
            List<IndexParam> requests, CollectionDefinition collection) {
        return requested(requests, collection, null);
    }

    static IndexSet requested(List<IndexParam> requests, CollectionDefinition collection, IndexSet registered) {
        Checks.require(
                requests != null && !requests.isEmpty() && requests.size() <= 4,
                "CreateIndex requires 1..4 per-field definitions");
        List<IndexDefinition> result = new ArrayList<>();
        for (IndexParam request : requests) {
            IndexDefinition existing = registered == null || request == null ? null
                    : registered.select(request.getFieldName(), null).orElse(null);
            result.add(IndexDefinition.forRegistration(request, collection, existing));
        }
        return new IndexSet(result);
    }

    /**
     * Validates all indexes attached to collection creation before beginning DDL.
     *
     * @param request the quick-create or explicit-schema request
     * @param collection the validated owning collection
     * @return the configured initial indexes
     */
    public static IndexSet initial(CreateCollectionReq request, CollectionDefinition collection) {
        if (request.getCollectionSchema() == null) {
            IndexParam.MetricType metric;
            try {
                metric = IndexParam.MetricType.valueOf(request.getMetricType());
            } catch (IllegalArgumentException | NullPointerException failure) {
                Checks.require(false, "Metric requires L2, IP or COSINE");
                throw new IllegalStateException("Invalid metric");
            }
            return requested(
                    Collections.singletonList(
                            IndexParam.builder()
                                    .fieldName(request.getVectorFieldName())
                                    .indexType(IndexParam.IndexType.AUTOINDEX)
                                    .metricType(metric)
                                    .build()),
                    collection);
        }
        List<IndexParam> parameters = request.getIndexParams();
        return parameters == null || parameters.isEmpty()
                ? new IndexSet(Collections.emptyList())
                : requested(parameters, collection);
    }

    /**
     * Reports whether every declared vector has its own registered index.
     *
     * @param collection the validated owning collection
     * @return whether all vector fields are indexed
     */
    public boolean coversVectorFields(CollectionDefinition collection) {
        return indexes.size() == collection.fields().stream().filter(FieldDefinition::isVector).count();
    }

    /**
     * Returns registrations in their persisted order.
     *
     * @return an independent mutable list of immutable definitions
     */
    public List<IndexDefinition> all() {
        return new ArrayList<>(indexes);
    }

    /**
     * Checks whether any indexes are configured for this collection.
     *
     * @return whether the registration set is empty
     */
    public boolean isEmpty() {
        return indexes.isEmpty();
    }

    /**
     * Selects every registration matching the supplied optional selectors.
     *
     * @param field the vector field, or null/empty for all
     * @param name the logical index name, or null/empty for all
     * @return independent matching registrations
     */
    public List<IndexDefinition> matching(String field, String name) {
        List<IndexDefinition> result = new ArrayList<>();
        for (IndexDefinition index : indexes) {
            if ((field == null || field.isEmpty() || field.equals(index.getFieldName()))
                    && (name == null || name.isEmpty() || name.equals(index.getIndexName()))) {
                result.add(index);
            }
        }
        return result;
    }

    /**
     * Resolves exactly one matching index or rejects an ambiguous request.
     *
     * @param field the optional vector field selector
     * @param name the optional logical index name selector
     * @return the unique matching registration, or empty
     */
    public Optional<IndexDefinition> select(String field, String name) {
        List<IndexDefinition> selected = matching(field, name);
        Checks.require(
                selected.size() <= 1, "Specify a vector field or index name to resolve ambiguity");
        return selected.isEmpty() ? Optional.empty() : Optional.of(selected.get(0));
    }

    /**
     * Validates every declared vector and physical identity before publishing read admission.
     *
     * @param sql the locked collection transaction
     * @param catalog the managed namespace directory
     * @param collection the validated collection
     * @throws SQLException when actual backend inspection fails
     */
    public void verifyForLoad(
            SqlContext sql, PersistentCatalog catalog, CollectionDefinition collection)
            throws SQLException {
        Checks.require(
                coversVectorFields(collection), "Create an index for every vector field before loading");
        PhysicalIndex physical = new PhysicalIndex(catalog);
        for (IndexDefinition index : indexes) {
            physical.verify(sql, collection, index);
        }
    }

    /**
     * Serializes the same array shape used by legacy singleton registrations.
     *
     * @return validated index metadata as JSON
     */
    public String encode() {
        return IndexDefinition.encodeAll(indexes);
    }
}
