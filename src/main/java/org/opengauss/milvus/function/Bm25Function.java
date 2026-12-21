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

package org.opengauss.milvus.function;

import io.milvus.common.clientenum.FunctionType;
import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.CreateCollectionReq;

import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.FieldDefinition;

import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Persists one explicit text-to-generated-sparse BM25 relationship without inventing public vectors.
 *
 * @since 0.1.0
 */
public final class Bm25Function {
    private final io.milvus.grpc.FunctionSchema logical;

    private Bm25Function(io.milvus.grpc.FunctionSchema logical) {
        this.logical = logical;
    }

    /**
     * Wraps the official immutable function already owned by a collection schema.
     *
     * @param logical the official immutable function
     * @return its adapter view
     */
    public static Bm25Function fromLogical(io.milvus.grpc.FunctionSchema logical) {
        return new Bm25Function(logical);
    }

    /**
     * Returns the immutable logical message for the collection builder.
     *
     * @return the official immutable function
     */
    public io.milvus.grpc.FunctionSchema logical() {
        return logical;
    }

    /**
     * Resolves stable adapter field identities after request parsing.
     *
     * @param collection the parsed collection schema
     * @return a function with resolved field identities
     */
    public Bm25Function bind(CollectionDefinition collection) {
        return fromLogical(logical.toBuilder().clearInputFieldIds().clearOutputFieldIds()
                .addInputFieldIds(collection.field(getInputName()).getFieldId())
                .addOutputFieldIds(collection.field(getOutputName()).getFieldId()).build());
    }

    /**
     * Parses only the supported function relationship, keeping response-only IDs locally assigned.
     *
     * @param schema the caller-owned official schema
     * @return its independent BM25 definition, or empty
     */
    public static Optional<Bm25Function> from(CreateCollectionReq.CollectionSchema schema) {
        List<CreateCollectionReq.Function> values = schema.getFunctionList();
        if (values == null || values.isEmpty()) {
            return Optional.empty();
        }
        Checks.require(
                values.size() == 1 && values.get(0) != null,
                "At most one BM25 function is supported");
        CreateCollectionReq.Function value = values.get(0);
        Checks.require(value != null && value.getClass() == CreateCollectionReq.Function.class,
                "Custom CreateCollectionReq.Function subclasses are unsupported");
        CreateCollectionReq.Function defaults = CreateCollectionReq.Function.builder().build();
        Checks.require(Objects.equals(value.getParams(), defaults.getParams()),
                "Unsupported parameter: params");
        Checks.require(
                value.getFunctionType() == FunctionType.BM25,
                "Only BM25 collection functions are supported");
        Checks.require(
                value.getInputFieldNames() != null
                        && value.getInputFieldNames().size() == 1
                        && value.getOutputFieldNames() != null
                        && value.getOutputFieldNames().size() == 1,
                "BM25 requires one input and one output");
        CreateCollectionReq.Function owned = CreateCollectionReq.Function.builder()
                .name(value.getName()).description(value.getDescription() == null ? "" : value.getDescription())
                .functionType(FunctionType.BM25)
                .inputFieldNames(Collections.singletonList(value.getInputFieldNames().get(0)))
                .outputFieldNames(Collections.singletonList(value.getOutputFieldNames().get(0))).build();
        Bm25Function result = fromLogical(io.milvus.v2.utils.SchemaUtils.convertToGrpcFunction(owned)
                .toBuilder().setId(0L).build());
        Checks.require(result.logical.getDescription().length() <= 65535, "BM25 description exceeds its budget");
        result.validateNames();
        return Optional.of(result);
    }

    private void validateNames() {
        Checks.name(logical.getName());
        Checks.fieldReference(getInputName());
        Checks.fieldReference(getOutputName());
        Checks.require(
                !getInputName().equals(getOutputName()) && logical.getId() >= 0L, "Invalid BM25 function identity");
        Checks.require(
                logical.getDescription().indexOf(0) < 0,
                "Invalid BM25 description");
    }

    /**
     * Checks decoded function ownership against every declared analyzer and generated field.
     *
     * @param collection the complete validated collection definition
     */
    public void validate(CollectionDefinition collection) {
        validateNames();
        Checks.require(logical.getType() == io.milvus.grpc.FunctionType.BM25
                        && logical.getInputFieldNamesCount() == 1 && logical.getOutputFieldNamesCount() == 1
                        && logical.getInputFieldIdsCount() == 1 && logical.getOutputFieldIdsCount() == 1
                        && logical.getParamsCount() == 0,
                "Invalid BM25 function metadata");
        Checks.require(logical.getInputFieldIds(0) == collection.field(getInputName()).getFieldId()
                        && logical.getOutputFieldIds(0) == collection.field(getOutputName()).getFieldId(),
                "BM25 references do not match field identities");
        FieldDefinition input = collection.field(getInputName());
        FieldDefinition output = collection.field(getOutputName());
        Checks.require(
                input.getType() == DataType.VarChar
                        && !input.isPrimary()
                        && input.isAnalyzerEnabled()
                        && !input.isFunctionOutput(),
                "BM25 requires an analyzed non-primary VARCHAR input");
        Checks.require(
                output.getType() == DataType.SparseFloatVector
                        && output.isFunctionOutput()
                        && !output.isNullable(),
                "BM25 requires a generated non-nullable sparse output");
        for (FieldDefinition field : collection.fields()) {
            Checks.require(
                    field.isAnalyzerEnabled() == field.getName().equals(getInputName()),
                    "Analyzer fields must match the BM25 input");
            Checks.require(
                    field.isFunctionOutput() == field.getName().equals(getOutputName()),
                    "Generated fields must match the BM25 output");
        }
    }

    /**
     * Rebuilds a fresh official function description with stable local field references.
     *
     * @param collection the owning schema
     * @return an independent official function object
     */
    public CreateCollectionReq.Function toPublic(CollectionDefinition collection) {
        return io.milvus.v2.utils.SchemaUtils.convertFromGrpcFunction(logical);
    }

    /**
     * Returns the source text field.
     *
     * @return its declared logical name
     */
    public String getInputName() {
        return logical.getInputFieldNames(0);
    }

    /**
     * Returns the generated logical sparse field.
     *
     * @return its declared logical name
     */
    public String getOutputName() {
        return logical.getOutputFieldNames(0);
    }
}
