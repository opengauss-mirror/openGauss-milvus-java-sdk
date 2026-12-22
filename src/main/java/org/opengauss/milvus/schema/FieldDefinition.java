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

import com.google.gson.JsonElement;

import io.milvus.param.ParamUtils;
import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.utils.ConvertUtils;

import java.util.Objects;
import java.util.Optional;

/**
 * Persisted field identity, separate from caller-owned official request objects.
 *
 * @since 0.1.0
 */
public final class FieldDefinition {
    private final io.milvus.grpc.FieldSchema logical;
    private final java.util.Map<String, String> parameters;
    private transient ValueConversion conversion;

    FieldDefinition(io.milvus.grpc.FieldSchema logical) {
        this(logical, 1000000000);
    }

    private final int capacity;

    FieldDefinition(io.milvus.grpc.FieldSchema logical, Integer capacity) {
        this.capacity = capacity == null ? 0 : capacity;
        this.logical = logical;
        this.parameters = new java.util.TreeMap<>();
        for (io.milvus.grpc.KeyValuePair parameter : logical.getTypeParamsList()) {
            Checks.require(parameters.put(parameter.getKey(), parameter.getValue()) == null,
                    "Duplicate field type parameter");
        }
        validate();
    }

    io.milvus.grpc.FieldSchema logical() {
        return logical;
    }

    /** Returns the ordinary sparse coordinate bound. */
    public int sparseCapacity() {
        return capacity;
    }

    private int parameter(String key) {
        return parameters.containsKey(key) ? Integer.parseInt(parameters.get(key)) : 0;
    }

    /**
     * Validates a supported official field and assigns its stable physical column identity.
     *
     * @param field the declared field metadata
     * @param id the stable internal field identifier
     * @return the validated immutable field definition
     */
    public static FieldDefinition from(CreateCollectionReq.FieldSchema field, int id) {
        return from(field, id, false);
    }

    /**
     * Parses fields while deriving generated output ownership from the explicit schema function.
     *
     * @param field the official field declaration
     * @param id the locally allocated stable field identity
     * @param isGenerated whether the schema function owns this logical output
     * @return independent validated field metadata
     */
    public static FieldDefinition from(
            CreateCollectionReq.FieldSchema field, int id, boolean isGenerated) {
        return fromDeclaration(field, id, isGenerated, true);
    }

    static FieldDefinition fromDeclaration(CreateCollectionReq.FieldSchema field, int id,
            boolean isGenerated, boolean isNew) {
        validateDeclaration(field, isGenerated, isNew);
        CreateCollectionReq.FieldSchema owned = CreateCollectionReq.FieldSchema.builder()
                .name(field.getName()).description(field.getDescription() == null ? "" : field.getDescription())
                .dataType(field.getDataType()).isPrimaryKey(Boolean.TRUE.equals(field.getIsPrimaryKey()))
                .autoID(Boolean.TRUE.equals(field.getAutoID())).isNullable(Boolean.TRUE.equals(field.getIsNullable()))
                .dimension(field.getDimension()).maxLength(field.getMaxLength())
                .maxCapacity(field.getMaxCapacity()).elementType(field.getElementType())
                .defaultValue(field.getDefaultValue()).enableAnalyzer(field.getEnableAnalyzer())
                .build();
        io.milvus.grpc.FieldSchema.Builder builder = io.milvus.v2.utils.SchemaUtils
                .convertToGrpcFieldSchema(owned).toBuilder().setFieldID(id).setIsFunctionOutput(isGenerated);
        // The Java builder supplies a default string width even for non-string fields.
        java.util.Map<String, String> params = new java.util.TreeMap<>();
        for (io.milvus.grpc.KeyValuePair item : builder.getTypeParamsList()) {
            params.put(item.getKey(), item.getValue());
        }
        putNumber(params, "dim", field.getDimension());
        if (field.getDataType() == DataType.VarChar
                || field.getDataType() == DataType.Array && field.getElementType() == DataType.VarChar) {
            putNumber(params, "max_length", field.getMaxLength());
        } else {
            params.remove("max_length");
        }
        putNumber(params, "max_capacity", field.getMaxCapacity());
        if (!Boolean.TRUE.equals(field.getEnableAnalyzer())) {
            params.remove("enable_analyzer");
        }
        if (field.getElementType() != null) {
            builder.setElementType(io.milvus.grpc.DataType.valueOf(field.getElementType().name()));
        }
        builder.clearTypeParams();
        params.forEach((key, value) -> builder.addTypeParams(io.milvus.grpc.KeyValuePair.newBuilder()
                .setKey(key).setValue(value)));
        FieldDefinition result = new FieldDefinition(builder.build());
        if (isNew) {
            result.requireNewFieldName();
            Checks.require(result.getType() != DataType.BinaryVector || result.getDimension() <= 32768,
                    "Binary dimension must not exceed 32768 on creation");
            Checks.require(!result.isVector() || !result.isNullable()
                            || result.getType() == DataType.BinaryVector
                            || result.getType() == DataType.SparseFloatVector,
                    "Only binary and sparse vectors may be declared nullable");
        }
        return result;
    }

    private static void validateDeclaration(
            CreateCollectionReq.FieldSchema field, boolean isGenerated, boolean isNew) {
        Checks.require(field != null, "Field declaration is required");
        if (isNew) {
            Checks.fieldName(field.getName());
        } else {
            Checks.fieldReference(field.getName());
        }
        checkSupportedField(field);
        // The shared wire format represents the standard analyzer by enable_analyzer alone.
        java.util.Map<String, Object> analyzer = field.getAnalyzerParams();
        Checks.require(analyzer == null || analyzer.isEmpty()
                        || Boolean.TRUE.equals(field.getEnableAnalyzer()) && analyzer.size() == 1
                        && "standard".equals(analyzer.get("type")),
                "Only the default standard analyzer is supported");
        Checks.require(field.getDataType() != null, "Field data type is required");
        Checks.require(field.getIsFunctionOutput() == null || field.getIsFunctionOutput() == isGenerated,
                "Function output flags must match the schema function");
        Checks.require((!Boolean.TRUE.equals(field.getIsPrimaryKey()) && !isVectorType(field.getDataType()))
                        || field.getDefaultValue() == null,
                "Primary and vector fields cannot have defaults");
        Checks.require(field.getDataType() != DataType.Array || field.getElementType() != null,
                "Array fields require an element type");
        Checks.require(field.getDefaultValue() == null || ParamUtils.objectToValueField(
                        field.getDefaultValue(), io.milvus.grpc.DataType.valueOf(field.getDataType().name())) != null,
                "Default value must have its declared official scalar type");
        if (field.getDefaultValue() instanceof Number) {
            Checks.require(Double.isFinite(((Number) field.getDefaultValue()).doubleValue()),
                    "Defaults must be finite");
        }
    }

    private static void putNumber(java.util.Map<String, String> params, String key, Integer value) {
        if (value != null && value != 0) {
            params.put(key, value.toString());
        } else {
            params.remove(key);
        }
    }

    /**
     * Checks decoded metadata as well as new field declarations.
     */
    public void validate() {
        if (conversion != null) {
            return;
        }
        Checks.fieldReference(getName());
        Checks.require(logical.getFieldID() >= 100 && logical.getFieldID() <= Integer.MAX_VALUE,
                "Invalid field metadata");
        sqlType();
        Checks.require(
                !isPrimary() || getType() == DataType.Int64 || getType() == DataType.VarChar,
                "Primary keys require Int64 or VarChar");
        Checks.require(
                !isAutoId()
                        || (isPrimary()
                                && (getType() == DataType.Int64 || getType() == DataType.VarChar)),
                "AutoID requires an Int64 or VarChar primary key");
        Checks.require(
                !isPrimary() || (!isNullable() && !logical.hasDefaultValue()),
                "Primary fields cannot be nullable or have defaults");
        Checks.require(
                !isVector() || (!logical.hasDefaultValue() && (!isNullable() || getType() != DataType.FloatVector)),
                "FloatVector cannot be nullable and vectors cannot have defaults");
        validateArray();
        Checks.require(
                !isFunctionOutput() || getType() == DataType.SparseFloatVector,
                "Generated function outputs require sparse fields");
        java.util.Map<String, Object> analyzerParams = io.milvus.v2.utils.SchemaUtils
                .convertFromGrpcFieldSchema(logical).getAnalyzerParams();
        Checks.require(
                analyzerParams == null
                        || analyzerParams.isEmpty()
                        || (isAnalyzerEnabled()
                                && analyzerParams.size() == 1
                                && "standard".equals(analyzerParams.get("type"))),
                "Only the default standard analyzer is supported");
        Object typedDefault = validateDefault().orElse(null);
        validateDimension();
        if (getType() == DataType.VarChar) {
            Checks.require(
                    getMaxLength() > 0 && getMaxLength() <= 65535,
                    "VarChar maxLength must be 1..65535 bytes");
        }
        conversion = new ValueConversion(
                getType(), getType() == DataType.Array ? getElementType() : null, typedDefault,
                parameter("dim"), parameter("max_length"), parameter("max_capacity"));
    }

    void requireNewFieldName() {
        Checks.fieldName(getName());
    }

    private void validateDimension() {
        if (!isVector()) {
            Checks.require(!parameters.containsKey("dim"), "Only vector fields accept a dimension");
            return;
        }
        if (getType() == DataType.SparseFloatVector) {
            Checks.require(isFunctionOutput() || capacity > 0 && capacity <= 1000000000, "Invalid sparse capacity");
            Checks.require(getDimension() == 0, "Sparse fields do not declare a dense dimension");
            return;
        }
        if (getType() == DataType.BinaryVector) {
            Checks.require(
                    getDimension() >= 8 && getDimension() <= 83886080 && getDimension() % 8 == 0,
                    "Binary dimension must be a multiple of 8 in 8..83886080");
            return;
        }
        Checks.require(
                getDimension() > 0 && getDimension() <= 16000, "Dense vector dimension must be 1..16000");
    }

    private Optional<Object> validateDefault() {
        if (!logical.hasDefaultValue()) {
            return Optional.empty();
        }
        if (getType() == DataType.JSON) {
            Checks.require(false, "JSON defaults are not supported by the Milvus baseline");
            throw new IllegalStateException("Unsupported JSON default");
        }
        Object value = ParamUtils.valueFieldToObject(logical.getDefaultValue(), logical.getDataType());
        Checks.require(value != null && logical.getDefaultValue().equals(
                        ParamUtils.objectToValueField(value, logical.getDataType())),
                "Default value must have its declared official scalar type");
        if (value instanceof Number) {
            Checks.require(
                    Double.isFinite(((Number) value).doubleValue()), "Defaults must be finite");
        }
        if (getType() == DataType.VarChar) {
            Checks.require(
                    String.class
                                    .cast(value)
                                    .getBytes(java.nio.charset.StandardCharsets.UTF_8)
                                    .length
                            <= getMaxLength(),
                    "Default VarChar exceeds maxLength bytes");
        }
        if (getType() == DataType.Int8 || getType() == DataType.Int16 || getType() == DataType.Int32) {
            long number = logical.getDefaultValue().getIntData();
            long minimum =
                    getType() == DataType.Int8
                            ? Byte.MIN_VALUE
                            : getType() == DataType.Int16 ? Short.MIN_VALUE : Integer.MIN_VALUE;
            long maximum =
                    getType() == DataType.Int8
                            ? Byte.MAX_VALUE
                            : getType() == DataType.Int16 ? Short.MAX_VALUE : Integer.MAX_VALUE;
            Checks.require(
                    number >= minimum && number <= maximum,
                    "Integer default is outside its field range");
        }
        return Optional.of(value);
    }

    /**
     * Reports whether omitted or null input may remain SQL NULL.
     *
     * @return whether the declared scalar field allows null
     */
    public boolean isNullable() {
        return logical.getNullable();
    }

    /**
     * Restores typed scalar defaults without converting integer values through double.
     *
     * @return the optional immutable typed scalar default
     */
    public Optional<Object> getDefaultValue() {
        return Optional.ofNullable(conversion.defaultValue);
    }

    /**
     * Applies the official value conversion using the validated field metadata.
     *
     * @param value the value submitted to the codec
     * @return the SDK's converted value
     */
    public Object convertValue(JsonElement value) {
        return ParamUtils.checkFieldValue(
                getName(), conversion.type, conversion.elementType, conversion.dimension,
                conversion.maxLength, conversion.maxCapacity, isNullable(), conversion.defaultValue, value);
    }

    private static final class ValueConversion {
        private final io.milvus.grpc.DataType type;
        private final io.milvus.grpc.DataType elementType;
        private final Object defaultValue;
        private final DataType publicType;
        private final int dimension;
        private final int maxLength;
        private final int maxCapacity;

        private ValueConversion(DataType type, DataType elementType, Object defaultValue,
                int dimension, int maxLength, int maxCapacity) {
            this.type = ConvertUtils.toProtoDataType(type);
            this.elementType = ConvertUtils.toProtoDataType(elementType);
            this.defaultValue = defaultValue;
            this.publicType = type;
            this.dimension = dimension;
            this.maxLength = maxLength;
            this.maxCapacity = maxCapacity;
        }
    }

    /**
     * Returns the declared scalar array element type.
     *
     * @return the element type, or null for non-array fields
     */
    public DataType getElementType() {
        return Optional.of(logical.getElementType())
                .filter(type -> type != io.milvus.grpc.DataType.None)
                .map(ConvertUtils::toSdkDataType).orElse(null);
    }

    /**
     * Returns the declared array capacity.
     *
     * @return the maximum number of array elements
     */
    public int getMaxCapacity() {
        return conversion == null ? parameter("max_capacity") : conversion.maxCapacity;
    }

    /**
     * Returns the stable numeric field identity, including fields added after creation.
     *
     * @return the persistent field ID
     */
    public int getFieldId() {
        return (int) logical.getFieldID();
    }

    /**
     * Copies a VARCHAR definition with a validated nondecreasing byte length.
     *
     * @param length the new maximum UTF-8 byte length
     * @return an independent definition retaining the original ID
     */
    public FieldDefinition withMaxLength(int length) {
        Checks.require(
                getType() == DataType.VarChar && length >= getMaxLength(),
                "Only VARCHAR widening is supported");
        io.milvus.grpc.FieldSchema.Builder builder = logical.toBuilder().clearTypeParams();
        java.util.Map<String, String> widened = new java.util.TreeMap<>(parameters);
        widened.put("max_length", Integer.toString(length));
        widened.forEach((key, value) -> builder.addTypeParams(io.milvus.grpc.KeyValuePair.newBuilder()
                .setKey(key).setValue(value)));
        FieldDefinition result = new FieldDefinition(builder.build());
        result.validate();
        return result;
    }

    /**
     * Returns the internal SQL column; user field names never become unquoted SQL.
     *
     * @return the internal SQL column; user field names never become unquoted SQL
     */
    public String column() {
        return "f" + getFieldId();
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
     * Returns the stored type.
     *
     * @return the stored type
     */
    public DataType getType() {
        return conversion == null ? ConvertUtils.toSdkDataType(logical.getDataType()) : conversion.publicType;
    }

    /**
     * Reports a supported dense vector field.
     *
     * @return whether the declared type uses dense vector encoding
     */
    public boolean isVector() {
        return isVectorType(getType());
    }

    private static boolean isVectorType(DataType type) {
        return type == DataType.FloatVector
                || type == DataType.Float16Vector
                || type == DataType.BFloat16Vector
                || type == DataType.BinaryVector
                || type == DataType.SparseFloatVector;
    }

    /**
     * Returns the stored dimension.
     *
     * @return the stored dimension
     */
    public int getDimension() {
        return conversion == null ? parameter("dim") : conversion.dimension;
    }

    /**
     * Returns the stored max length.
     *
     * @return the stored max length
     */
    public int getMaxLength() {
        return conversion == null ? parameter("max_length") : conversion.maxLength;
    }

    /**
     * Reports whether the field is the logical primary key.
     *
     * @return whether the field is the logical primary key
     */
    public boolean isPrimary() {
        return logical.getIsPrimaryKey();
    }

    /**
     * Reports whether insertion allocates the primary key.
     *
     * @return whether insertion allocates the primary key
     */
    public boolean isAutoId() {
        return logical.getAutoID();
    }

    /**
     * Returns a whitelisted SQL type for this supported field.
     *
     * @return a whitelisted SQL type for this supported field
     */
    public String sqlType() {
        switch (getType()) {
            case Int8:
            case Int16:
                return "SMALLINT";
            case Int32:
                return "INTEGER";
            case Int64:
                return "BIGINT";
            case Bool:
                return "BOOLEAN";
            case Float:
                return "REAL";
            case Double:
                return "DOUBLE PRECISION";
            case VarChar:
                return "TEXT";
            case JSON:
            case Array:
            case SparseFloatVector:
                return "JSONB";
            case FloatVector:
            case BFloat16Vector:
            case Float16Vector:
                return "pg_catalog.vector(" + getDimension() + ")";
            case BinaryVector:
                return "pg_catalog.bit(" + getDimension() + ")";
            default:
                Checks.require(false, "Unsupported field type");
                throw new IllegalStateException("Unsupported field type");
        }
    }

    /** Returns whether the HNSW index needs a half-precision expression. */
    public boolean usesHalfExpression() {
        return getType() == DataType.Float16Vector && getDimension() > 2000;
    }

    /** Returns an index key derived solely from validated column identifiers and dimensions. */
    public String indexExpression() {
        return usesHalfExpression() ? "(" + column() + ")::halfvec(" + getDimension() + ")" : searchColumn();
    }

    /**
     * Returns the internal search column, keeping explicit sparse zero entries in the logical column.
     *
     * @return the stable SQL search-column name
     */
    public String searchColumn() {
        return getType() == DataType.SparseFloatVector ? column() + "_sparse" : column();
    }

    /**
     * Returns the SQL type used by exact search rather than logical projection storage.
     *
     * @return a whitelisted vector SQL type
     */
    public String searchSqlType() {
        return getType() == DataType.SparseFloatVector ? "pg_catalog.sparsevec(" + capacity + ")" : sqlType();
    }

    /**
     * Reports whether this field is generated and has no caller-writable storage column.
     *
     * @return whether the collection function owns its output
     */
    public boolean isFunctionOutput() {
        return logical.getIsFunctionOutput();
    }

    /**
     * Reports whether the BM25 input requested the supported analyzer.
     *
     * @return whether the input analyzer is enabled
     */
    public boolean isAnalyzerEnabled() {
        return "true".equals(parameters.get("enable_analyzer"));
    }

    /**
     * Builds an independent official field object for describe responses.
     *
     * @return an independent official field description
     */
    public CreateCollectionReq.FieldSchema toPublicField() {
        CreateCollectionReq.FieldSchema result = io.milvus.v2.utils.SchemaUtils.convertFromGrpcFieldSchema(logical);
        applyPublicDefaults(result);
        return result;
    }

    void applyPublicDefaults(CreateCollectionReq.FieldSchema result) {
        result.setDescription(logical.getDescription());
        result.setTypeParams(null);
        result.setIsDynamic(null);
        result.setIsFunctionOutput(isFunctionOutput() ? Boolean.TRUE : null);
        result.setEnableAnalyzer(isAnalyzerEnabled() ? Boolean.TRUE : null);
        if (!isAnalyzerEnabled()) {
            result.setAnalyzerParams(null);
        }
        if (getType() != DataType.VarChar && getType() != DataType.Array) {
            result.setMaxLength(65535);
        }
        if (getType() == DataType.Array) {
            result.setMaxLength(getMaxLength());
        } else {
            result.setElementType(null);
            result.setMaxCapacity(null);
        }
        if (!isVector() || getType() == DataType.SparseFloatVector) {
            result.setDimension(null);
        }
    }

    private static void checkSupportedField(CreateCollectionReq.FieldSchema field) {
        Checks.require(field != null && field.getClass() == CreateCollectionReq.FieldSchema.class,
                "Custom CreateCollectionReq.FieldSchema subclasses are unsupported");
        CreateCollectionReq.FieldSchema defaults = CreateCollectionReq.FieldSchema.builder().build();
        Checks.require(Objects.equals(field.getIsPartitionKey(), defaults.getIsPartitionKey()),
                "Unsupported parameter: isPartitionKey");
        Checks.require(Objects.equals(field.getIsClusteringKey(), defaults.getIsClusteringKey()),
                "Unsupported parameter: isClusteringKey");
        Checks.require(Objects.equals(field.getEnableMatch(), defaults.getEnableMatch()),
                "Unsupported parameter: enableMatch");
        Checks.require(Objects.equals(field.getTypeParams(), defaults.getTypeParams()),
                "Unsupported parameter: typeParams");
        Checks.require(Objects.equals(field.getMultiAnalyzerParams(), defaults.getMultiAnalyzerParams()),
                "Unsupported parameter: multiAnalyzerParams");
        Checks.require(Objects.equals(field.getExternalField(), defaults.getExternalField()),
                "Unsupported parameter: externalField");
        Checks.require(Objects.equals(field.getIsDynamic(), defaults.getIsDynamic()),
                "Unsupported parameter: isDynamic");
        Checks.require(Objects.equals(field.getIndexes(), defaults.getIndexes()),
                "Unsupported parameter: indexes");
    }

    private void validateArray() {
        Checks.require(getType() == DataType.Array
                        || (!parameters.containsKey("max_capacity") && getElementType() == null),
                "Only array fields accept a capacity or element type");
        if (getType() == DataType.Array) {
            Checks.require(
                    java.util.EnumSet.of(
                                    DataType.Bool,
                                    DataType.Int8,
                                    DataType.Int16,
                                    DataType.Int32,
                                    DataType.Int64,
                                    DataType.Float,
                                    DataType.Double,
                                    DataType.VarChar)
                            .contains(getElementType()),
                    "Arrays require a supported scalar element type");
            Checks.require(
                    getMaxCapacity() >= 1 && getMaxCapacity() <= 4096, "Array capacity must be 1..4096");
            Checks.require(!logical.hasDefaultValue(), "Array defaults are not supported");
            Checks.require(
                    getElementType() != DataType.VarChar || (getMaxLength() >= 1 && getMaxLength() <= 65535),
                    "VarChar array elements require maxLength");
        }
    }
}
