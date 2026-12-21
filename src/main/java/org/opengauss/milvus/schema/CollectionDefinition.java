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

package org.opengauss.milvus.schema;

import io.milvus.grpc.CollectionSchema;

import io.milvus.v2.common.ConsistencyLevel;
import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.CreateCollectionReq;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.UUID;

/**
 * Versioned Java SDK catalog definition; physical row keys are independent of Milvus logical keys.
 *
 * @since 0.1.0
 */
public final class CollectionDefinition {
    private CollectionSchema logical;
    private SqlCollectionMetadata sql = new SqlCollectionMetadata();

    // Derived immutable facades refer to the same official field messages.
    private List<FieldDefinition> fields;

    private CollectionDefinition() {}

    static CollectionDefinition decoded(CollectionSchema logical, SqlCollectionMetadata sql) {
        CollectionDefinition result = new CollectionDefinition();
        result.sql = sql.copy();
        result.setLogical(logical);
        result.validate();
        return result;
    }

    private void setLogical(CollectionSchema value) {
        logical = value;
        List<FieldDefinition> parsed = new ArrayList<>();
        for (io.milvus.grpc.FieldSchema field : value.getFieldsList()) {
            parsed.add(new FieldDefinition(field, sql.sparseCapacity.get(Long.toString(field.getFieldID()))));
        }
        fields = Collections.unmodifiableList(parsed);
    }

    private void setFields(List<FieldDefinition> values) {
        CollectionSchema.Builder builder = logical.toBuilder().clearFields();
        for (FieldDefinition field : values) {
            builder.addFields(field.logical());
        }
        logical = builder.build();
        fields = Collections.unmodifiableList(new ArrayList<>(values));
    }

    CollectionSchema logical() {
        return logical;
    }
    SqlCollectionMetadata sql() {
        return sql;
    }

    private CollectionDefinition copy() {
        CollectionDefinition result = new CollectionDefinition();
        result.logical = logical;
        result.sql = sql.copy();
        result.fields = fields;
        return result;
    }

    /**
     * Converts a supported explicit Schema without retaining any mutable caller objects.
     *
     * @param request the official request and its explicitly supported options
     * @return the validated collection definition
     */
    public static CollectionDefinition fromRequest(CreateCollectionReq request) {
        if (request.getCollectionSchema() == null) {
            return fromQuickRequest(request);
        }
        Checks.database(request.getDatabaseName());
        Checks.name(request.getCollectionName());
        checkExplicitOptions(request);
        CreateCollectionReq.CollectionSchema schema = request.getCollectionSchema();
        Checks.require(schema != null, "Use an explicit collection Schema");

        checkSchemaOptions(schema);
        CollectionDefinition result = allocate(request);
        CollectionSchema.Builder logical = result.logical.toBuilder()
                .setEnableDynamicField(schema.isEnableDynamicField());
        org.opengauss.milvus.function.Bm25Function function =
                org.opengauss.milvus.function.Bm25Function.from(schema).orElse(null);
        List<FieldDefinition> declared = new ArrayList<>();
        Checks.require(schema.getFieldSchemaList() != null, "Schema fields are required");
        for (CreateCollectionReq.FieldSchema field : schema.getFieldSchemaList()) {
            boolean isGenerated = function != null && function.getOutputName().equals(field.getName());
            declared.add(FieldDefinition.from(field, 100 + declared.size(), isGenerated));
        }
        result.logical = logical.build();
        result.setFields(declared);
        result.logical = result.logical.toBuilder()
                .setAutoID(declared.stream().anyMatch(FieldDefinition::isAutoId)).build();
        for (FieldDefinition field : result.storageFields()) {
            if (field.getType() == DataType.SparseFloatVector) {
                result.sql.sparseCapacity.put(Integer.toString(field.getFieldId()), field.sparseCapacity());
            }
        }
        Checks.require(declared.size() <= 64 && declared.stream().filter(FieldDefinition::isVector).count() <= 4,
                "Schema allows 64 fields and four vector fields");
        if (function != null) {
            result.logical = result.logical.toBuilder().addFunctions(function.bind(result).logical()).build();
        }
        result.sql.nextFieldId = 100 + declared.size();
        result.sql.schemaRevision = 1;
        result.validate();
        Checks.require(
                !Boolean.TRUE.equals(request.getAutoID()) || result.primary().isAutoId(),
                "Conflicting AutoID declarations");
        return result;
    }

    private static void checkExplicitOptions(CreateCollectionReq request) {
        Checks.require(request != null && request.getClass() == CreateCollectionReq.class,
                "Custom CreateCollectionReq subclasses are unsupported");
        CreateCollectionReq defaults = CreateCollectionReq.builder().collectionName("baseline").build();
        Checks.require(Objects.equals(request.getDimension(), defaults.getDimension()),
                "Unsupported parameter: dimension");
        Checks.require(Objects.equals(request.getPrimaryFieldName(), defaults.getPrimaryFieldName()),
                "Unsupported parameter: primaryFieldName");
        Checks.require(Objects.equals(request.getIdType(), defaults.getIdType()),
                "Unsupported parameter: idType");
        Checks.require(Objects.equals(request.getMaxLength(), defaults.getMaxLength()),
                "Unsupported parameter: maxLength");
        Checks.require(Objects.equals(request.getVectorFieldName(), defaults.getVectorFieldName()),
                "Unsupported parameter: vectorFieldName");
        Checks.require(Objects.equals(request.getMetricType(), defaults.getMetricType()),
                "Unsupported parameter: metricType");
        Checks.require(Objects.equals(request.getNumShards(), defaults.getNumShards()),
                "Unsupported parameter: numShards");
        Checks.require(Objects.equals(request.getNumPartitions(), defaults.getNumPartitions()),
                "Unsupported parameter: numPartitions");
        Checks.require(Objects.equals(request.getProperties(), defaults.getProperties()),
                "Unsupported parameter: properties");
    }

    private static void checkSchemaOptions(CreateCollectionReq.CollectionSchema schema) {
        Checks.require(schema != null && schema.getClass() == CreateCollectionReq.CollectionSchema.class,
                "Custom CreateCollectionReq.CollectionSchema subclasses are unsupported");
        CreateCollectionReq.CollectionSchema defaults = CreateCollectionReq.CollectionSchema.builder().build();
        Checks.require(Objects.equals(schema.getStructFields(), defaults.getStructFields()),
                "Unsupported parameter: structFields");
        Checks.require(Objects.equals(schema.getExternalSource(), defaults.getExternalSource()),
                "Unsupported parameter: externalSource");
        Checks.require(Objects.equals(schema.getExternalSpec(), defaults.getExternalSpec()),
                "Unsupported parameter: externalSpec");
    }

    private static CollectionDefinition fromQuickRequest(CreateCollectionReq request) {
        Checks.require(request != null && request.getClass() == CreateCollectionReq.class,
                "Custom CreateCollectionReq subclasses are unsupported");
        CreateCollectionReq defaults = CreateCollectionReq.builder().collectionName("baseline").build();
        Checks.require(Objects.equals(request.getNumShards(), defaults.getNumShards()),
                "Unsupported parameter: numShards");
        Checks.require(Objects.equals(request.getCollectionSchema(), defaults.getCollectionSchema()),
                "Unsupported parameter: collectionSchema");
        Checks.require(Objects.equals(request.getIndexParams(), defaults.getIndexParams()),
                "Unsupported parameter: indexParams");
        Checks.require(Objects.equals(request.getNumPartitions(), defaults.getNumPartitions()),
                "Unsupported parameter: numPartitions");
        Checks.require(Objects.equals(request.getProperties(), defaults.getProperties()),
                "Unsupported parameter: properties");

        CreateCollectionReq.FieldSchema primary =
                CreateCollectionReq.FieldSchema.builder()
                        .name(request.getPrimaryFieldName())
                        .dataType(request.getIdType())
                        .isPrimaryKey(true)
                        .autoID(request.getAutoID())
                        .maxLength(request.getMaxLength())
                        .build();
        CreateCollectionReq.FieldSchema vector =
                CreateCollectionReq.FieldSchema.builder()
                        .name(request.getVectorFieldName())
                        .dataType(DataType.FloatVector)
                        .dimension(request.getDimension())
                        .build();
        CreateCollectionReq.CollectionSchema schema =
                CreateCollectionReq.CollectionSchema.builder()
                        .enableDynamicField(Boolean.TRUE.equals(request.getEnableDynamicField()))
                        .fieldSchemaList(Arrays.asList(primary, vector))
                        .build();
        return fromRequest(
                CreateCollectionReq.builder()
                        .collectionName(request.getCollectionName())
                        .databaseName(request.getDatabaseName())
                        .description(request.getDescription())
                        .collectionSchema(schema)
                        .consistencyLevel(request.getConsistencyLevel())
                        .build());
    }

    private static CollectionDefinition allocate(CreateCollectionReq request) {
        CollectionDefinition result = new CollectionDefinition();
        result.logical = CollectionSchema.newBuilder().setName(request.getCollectionName())
                .setDescription(request.getDescription() == null ? "" : request.getDescription()).build();
        result.assignStorageIdentity();
        result.sql.consistency =
                request.getConsistencyLevel() == null
                        ? ConsistencyLevel.BOUNDED
                        : request.getConsistencyLevel();
        return result;
    }

    private void assignStorageIdentity() {
        UUID identity = UUID.randomUUID();
        sql.tableName = "_og_data_" + identity.toString().replace("-", "");
        sql.partitions = new LinkedHashMap<>();
        sql.partitions.put("_default", false);
        sql.collectionId = identity.getMostSignificantBits() & Long.MAX_VALUE;
    }

    private void validate() {
        CatalogDefinitionCodec.validateCollection(logical);
        Checks.name(getName());
        Checks.require(sql.consistency != null, "Invalid collection consistency level");
        Checks.require(
                fields != null && !fields.isEmpty(),
                "Schema requires fields");
        Set<String> names = new HashSet<>();
        Set<String> columns = new HashSet<>();
        int primaryCount = 0;
        int vectorCount = 0;
        for (FieldDefinition field : fields) {
            field.validate();
            Checks.require(names.add(field.getName()), "Duplicate field name");
            Checks.require(columns.add(field.column()), "Duplicate persisted field identity");
            if (field.isPrimary()) {
                primaryCount++;
            }
            if (field.isVector()) {
                vectorCount++;
            }
        }
        Checks.require(
                primaryCount == 1
                        && vectorCount >= 1,
                "Schema requires one primary and at least one supported vector field");
        Checks.require(logical.getAutoID() == primary().isAutoId(), "Inconsistent AutoID");
        Checks.require(sql.sparseCapacity.size() == storageFields().stream()
                        .filter(field -> field.getType() == DataType.SparseFloatVector).count(),
                "Invalid sparse capacity map");
        validateFunctions();
        validateEvolution();
        validatePartitions();
    }

    private void validateFunctions() {
        java.util.Optional<org.opengauss.milvus.function.Bm25Function> function = bm25();
        if (function.isPresent()) {
            function.get().validate(this);
            return;
        }
        for (FieldDefinition field : fields) {
            Checks.require(
                    !field.isFunctionOutput() && !field.isAnalyzerEnabled(),
                    "Analyzers and generated outputs require a BM25 function");
        }
    }

    private void validateEvolution() {
        Checks.require(sql.schemaRevision >= 1 && sql.nextFieldId > 100, "Invalid schema evolution metadata");
        for (FieldDefinition field : fields) {
            Checks.require(field.getFieldId() < sql.nextFieldId, "Invalid next field identity");
        }
    }

    private void validatePartitions() {
        Checks.require(sql.partitions != null && sql.partitions.containsKey("_default"),
                "Invalid partition metadata");
        for (Map.Entry<String, Boolean> entry : sql.partitions.entrySet()) {
            Checks.name(entry.getKey());
            Checks.require(entry.getValue() != null, "Partition load state is required");
        }
    }

    /**
     * Decodes and validates the persisted catalog version before using physical identifiers.
     *
     * @param value the value to validate or convert
     * @return the validated persisted collection definition
     */
    public static CollectionDefinition fromJson(String value) {
        return CatalogDefinitionCodec.decode(value);
    }

    /** Decodes a directory row and verifies its physical and logical identities. */
    public static CollectionDefinition fromCatalog(java.sql.ResultSet rows) throws java.sql.SQLException {
        CollectionDefinition result = fromJson(rows.getString(1));
        result.sql.tableName = rows.getString(2);
        Checks.require(result.sql.tableName.matches("_og_data_[a-f0-9]{32}")
                        && result.getName().equals(rows.getString(3))
                        && result.sql.partitions.containsValue(true) == rows.getBoolean(4),
                "Invalid collection directory identity or load state");
        return result;
    }

    /** Returns the same schema with an expanded ordinary sparse field. */
    public CollectionDefinition expanded(FieldDefinition field) {
        SqlCollectionMetadata updated = evolved().sql;
        updated.sparseCapacity.put(Integer.toString(field.getFieldId()), 1000000000);
        return decoded(logical, updated);
    }

    /**
     * Serializes in the current catalog envelope.
     *
     * @return the encoded catalog definition
     */
    public String toJson() {
        return CatalogDefinitionCodec.encode(this);
    }

    /**
     * Returns the adapter schema revision independently of its catalog storage format.
     *
     * @return the persisted revision
     */
    public int getSchemaRevision() {
        return sql.schemaRevision;
    }

    private int nextIdentity() {
        return sql.nextFieldId;
    }

    private CollectionDefinition evolved() {
        CollectionDefinition result = copy();
        result.sql.nextFieldId = nextIdentity();
        Checks.require(getSchemaRevision() < Integer.MAX_VALUE, "Schema revision is exhausted");
        result.sql.schemaRevision = getSchemaRevision() + 1;
        return result;
    }

    /**
     * Adds an optional or default-backed scalar field with a fresh persistent identity.
     *
     * @param field the official field declaration
     * @return an independent evolved collection definition
     */
    public CollectionDefinition withAddedField(CreateCollectionReq.FieldSchema field) {
        int identity = nextIdentity();
        Checks.require(identity < Integer.MAX_VALUE, "Field identity space is exhausted");
        FieldDefinition added = FieldDefinition.from(field, identity);
        Checks.require(!added.isPrimary() && !added.isVector(), "Only scalar fields may be added");
        Checks.require(
                added.isNullable() || added.getDefaultValue().isPresent(),
                "Added fields require nullable or a default value");
        CollectionDefinition result = evolved();
        List<FieldDefinition> updated = new ArrayList<>(fields);
        updated.add(added);
        Checks.require(updated.size() <= 64, "At most 64 fields may be declared");
        result.setFields(updated);
        result.sql.nextFieldId = identity + 1;
        result.validate();
        return result;
    }

    /**
     * Removes an existing unprotected scalar field without recycling its ID.
     *
     * @param field the existing managed field
     * @return an independent evolved collection definition
     */
    public CollectionDefinition withRemovedField(FieldDefinition field) {
        Checks.require(
                !field.isPrimary() && !field.isVector(), "Primary and vector fields are protected");
        Checks.require(
                field(field.getName()).getFieldId() == field.getFieldId(),
                "Field identity does not match");
        CollectionDefinition result = evolved();
        List<FieldDefinition> updated = new ArrayList<>(fields);
        updated.removeIf(value -> value.getName().equals(field.getName()));
        result.setFields(updated);
        result.validate();
        return result;
    }

    /**
     * Widens an existing VARCHAR field without changing any identity.
     *
     * @param name the existing field name
     * @param length the new maximum UTF-8 byte length
     * @return an independent evolved definition
     */
    public CollectionDefinition withMaxLength(String name, int length) {
        FieldDefinition existing = field(name);
        FieldDefinition widened = existing.withMaxLength(length);
        if (length == existing.getMaxLength()) {
            return copy();
        }
        CollectionDefinition result = evolved();
        List<FieldDefinition> updated = new ArrayList<>(fields);
        for (int index = 0; index < updated.size(); index++) {
            if (updated.get(index).getName().equals(name)) {
                updated.set(index, widened);
            }
        }
        result.setFields(updated);
        result.validate();
        return result;
    }

    /**
     * Reports whether physical rows have a persistent partition scope column.
     *
     * @return whether partition storage is enabled
     */
    public boolean hasPartitionStorage() {
        return sql.partitions != null;
    }

    /**
     * Enables explicit partitions without changing fields, identity or schema revision.
     *
     * @param isDefaultLoaded the default partition load state
     * @return an independent partition-aware definition
     */
    public CollectionDefinition withPartitions(boolean isDefaultLoaded) {
        return withPartitionLoading(Collections.singletonList("_default"), isDefaultLoaded);
    }

    /**
     * Lists independent logical partition names, including the permanent default partition.
     *
     * @return the managed partition names
     */
    public List<String> partitionNames() {
        return hasPartitionStorage()
                ? new ArrayList<>(sql.partitions.keySet())
                : Collections.singletonList("_default");
    }

    /**
     * Checks for a registered partition, including the implicit default in legacy collections.
     *
     * @param name the partition name
     * @return whether the partition exists
     */
    public boolean hasPartition(String name) {
        return hasPartitionStorage() ? sql.partitions.containsKey(name) : "_default".equals(name);
    }

    /**
     * Returns one explicit partition's stored read-admission state.
     *
     * @param name the registered partition name
     * @return whether the partition is loaded
     */
    public boolean partitionLoaded(String name) {
        Checks.require(
                hasPartitionStorage() && sql.partitions.containsKey(name), "partition not found");
        return sql.partitions.get(name);
    }

    /**
     * Adds a named partition without changing existing read-admission states.
     *
     * @param name the validated partition name
     * @param isLoaded the new partition's admission state
     * @return an independent definition
     */
    public CollectionDefinition withPartition(String name, boolean isLoaded) {
        Checks.name(name);
        Checks.require(hasPartitionStorage(), "Explicit partition storage is required");
        CollectionDefinition result = copy();
        result.sql.partitions.putIfAbsent(name, isLoaded);
        result.validate();
        return result;
    }

    /**
     * Removes only an unloaded nondefault partition from metadata.
     *
     * @param name the partition name
     * @return an independent definition
     */
    public CollectionDefinition withoutPartition(String name) {
        Checks.require(
                hasPartitionStorage() && !"_default".equals(name),
                "The default partition is protected");
        Checks.require(
                !sql.partitions.containsKey(name) || !sql.partitions.get(name),
                "Release the partition before dropping it");
        CollectionDefinition result = copy();
        result.sql.partitions.remove(name);
        result.validate();
        return result;
    }

    /**
     * Changes only validated selected partition states without mutating the original definition.
     *
     * @param names the existing partition names
     * @param isLoaded the new admission state
     * @return an independent definition
     */
    public CollectionDefinition withPartitionLoading(List<String> names, boolean isLoaded) {
        Checks.require(
                hasPartitionStorage() && names != null && sql.partitions.keySet().containsAll(names),
                "Unknown partition load target");
        CollectionDefinition result = copy();
        for (String name : names) {
            result.sql.partitions.put(name, isLoaded);
        }
        result.validate();
        return result;
    }

    /**
     * Copies a renamed definition without reallocating any physical or field identity.
     *
     * @param name the new validated logical name
     * @return an independent renamed definition
     */
    public CollectionDefinition withName(String name) {
        Checks.name(name);
        CollectionDefinition result = copy();
        result.logical = result.logical.toBuilder().setName(name).build();
        result.validate();
        return result;
    }

    /**
     * Checks field names against the new-field Unicode contract before creating storage.
     */
    public void validateForNewStorage() {
        fields.forEach(FieldDefinition::requireNewFieldName);
    }

    /**
     * Returns the stored name.
     *
     * @return the stored name
     */
    public String getName() {
        return logical.getName();
    }

    /**
     * Returns the stored description.
     *
     * @return the stored description
     */
    public String getDescription() {
        return logical.getDescription();
    }

    /**
     * Returns the stored table name.
     *
     * @return the stored table name
     */
    public String getTableName() {
        return sql.tableName;
    }

    /**
     * Returns the stored collection id.
     *
     * @return the stored collection id
     */
    public long getCollectionId() {
        return sql.collectionId;
    }

    /**
     * Returns the stored consistency.
     *
     * @return the stored consistency
     */
    public ConsistencyLevel getConsistency() {
        return sql.consistency;
    }

    /**
     * Reports whether undeclared row values use the collection's dynamic JSON object.
     *
     * @return whether this collection accepts dynamic fields
     */
    public boolean hasDynamic() {
        return logical.getEnableDynamicField();
    }

    /**
     * Returns immutable field identities in declaration order.
     *
     * @return the immutable declared field list
     */
    public List<FieldDefinition> fields() {
        return Collections.unmodifiableList(fields);
    }

    /**
     * Returns the immutable logical BM25 relationship when explicitly declared.
     *
     * @return the managed function, or empty
     */
    public java.util.Optional<org.opengauss.milvus.function.Bm25Function> bm25() {
        return logical.getFunctionsCount() == 0 ? java.util.Optional.empty()
                : java.util.Optional.of(org.opengauss.milvus.function.Bm25Function.fromLogical(
                        logical.getFunctions(0)));
    }

    /**
     * Returns caller-writable fields that actually exist in the managed physical table.
     *
     * @return a fresh ordered storage-field list
     */
    public List<FieldDefinition> storageFields() {
        List<FieldDefinition> result = new ArrayList<>();
        for (FieldDefinition field : fields) {
            if (!field.isFunctionOutput()) {
                result.add(field);
            }
        }
        return result;
    }

    /**
     * Returns the logical primary-key field.
     *
     * @return the declared primary-key field
     */
    public FieldDefinition primary() {
        for (FieldDefinition field : fields) {
            if (field.isPrimary()) {
                return field;
            }
        }
        throw new IllegalStateException("Missing primary key");
    }

    /**
     * Resolves a declared field without accepting arbitrary SQL expressions.
     *
     * @param fieldName the declared logical field name
     * @return the resolved declared field
     */
    public FieldDefinition field(String fieldName) {
        for (FieldDefinition field : fields) {
            if (field.getName().equals(fieldName)) {
                return field;
            }
        }
        Checks.require(false, "Unknown declared field");
        throw new IllegalStateException("Unknown field");
    }

    /**
     * Rebuilds a fresh official Schema for each response.
     *
     * @return an independent official collection schema
     */
    public CreateCollectionReq.CollectionSchema toPublicSchema() {
        CreateCollectionReq.CollectionSchema schema =
                io.milvus.v2.utils.SchemaUtils.convertFromGrpcCollectionSchema(logical);
        schema.setExternalSpec(null);
        for (int index = 0; index < fields.size(); index++) {
            fields.get(index).applyPublicDefaults(schema.getFieldSchemaList().get(index));
        }
        return schema;
    }

    /**
     * Reports the versioned protocol for independently indexed vector fields.
     *
     * @return whether multiple vector fields are declared
     */
    public boolean hasMultipleVectors() {
        return fields.stream().filter(FieldDefinition::isVector).count() > 1;
    }
}
