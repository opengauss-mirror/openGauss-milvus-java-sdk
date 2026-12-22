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

package org.opengauss.milvus.expression;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import io.milvus.v2.common.DataType;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.CollectionDefinition;
import org.opengauss.milvus.schema.SchemaTest;

import java.math.BigDecimal;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

/**
 * Expression boundaries: typed literals, template binding, injection rejection and parser budgets.
 *
 * @since 0.1.0
 */
public class FilterCompilerTest {
    @Test
    public void arithmeticUsesNumericTypesOperatorPrecedenceAndOrderedBindings() {
        SqlFilter filter = FilterCompiler.compile(schema(),
                "(age + {increment}) * 3 % 5 == 4 and -custom_key / 2 < 0",
                Collections.singletonMap("increment", 2L));
        assertEquals("((((((\"f103\"::bigint + ?::bigint) * ?::bigint) % ?::bigint) = ?)"
                + " AND (((- \"f100\"::bigint) / ?::bigint) < ?)))", "(" + filter.sql() + ")");
        assertEquals(Arrays.asList(2L, 3L, 5L, 4L, 2L, 0D), filter.parameters());
        assertThrows(OpenGaussMilvusException.class,
                () -> FilterCompiler.compile(schema(), "title + 2 > 1", Collections.emptyMap()));
        assertThrows(OpenGaussMilvusException.class,
                () -> FilterCompiler.compile(schema(), "flag * 2 == 2", Collections.emptyMap()));
    }

    @Test
    public void scalarTemplatesBindValuesInsteadOfEmittingThemAsSql() {
        Map<String, Object> values = new HashMap<>();
        String payload = "x' OR TRUE --";
        values.put("name", payload);
        values.put("ids", Arrays.asList(9007199254740993L, 2L));
        SqlFilter filter =
                FilterCompiler.compile(schema(), "title == {name} and custom_key in {ids}", values);
        assertFalse(filter.sql().contains(payload));
        assertEquals(Arrays.asList(payload, 9007199254740993L, 2L), filter.parameters());
        assertThrows(UnsupportedOperationException.class, () -> filter.parameters().clear());
    }

    @Test
    public void preservesLargeIntegersAndBooleanPrecedence() {
        SqlFilter filter =
                FilterCompiler.compile(
                        schema(),
                        "custom_key >= 9007199254740993 and (flag == true or not (flag == false))",
                        Collections.emptyMap());
        assertEquals(Arrays.asList(9007199254740993L, true, false), filter.parameters());
        assertTrue(filter.sql().contains("AND"));
        assertTrue(filter.sql().contains("OR"));
        assertTrue(filter.sql().contains("NOT"));
        SqlFilter distinct =
                FilterCompiler.compile(
                        schema(), "9007199254740993 == 9007199254740992", Collections.emptyMap());
        assertFalse(distinct.parameters().get(0).equals(distinct.parameters().get(1)));
    }

    @Test
    public void emptyMembershipNeverBecomesAnUnfilteredQuery() {
        assertEquals(
                "FALSE",
                FilterCompiler.compile(schema(), "custom_key in []", Collections.emptyMap()).sql());
        assertEquals(
                "(\"f100\" IS NOT NULL)",
                FilterCompiler.compile(schema(), "custom_key not in []", Collections.emptyMap())
                        .sql());
        assertEquals(
                "(\"f103\" IS NOT NULL)",
                FilterCompiler.compile(schema(), "age not in []", Collections.emptyMap()).sql());
        assertTrue(
                FilterCompiler.compile(schema(), "age is not null", Collections.emptyMap())
                        .parameters()
                        .isEmpty());
    }

    @Test
    public void rejectsInvalidTypesTrailingSqlUnknownFieldsAndMissingTemplates() {
        java.util.List<String> expressions =
                Arrays.asList(
                        "custom_key == '1'",
                        "custom_key == 1.5",
                        "custom_key == 9223372036854775808",
                        "title == 1",
                        "flag > false",
                        "unknown == 1",
                        "custom_key == {missing}",
                        "custom_key == 1; select 1",
                        "embedding == 1",
                        "custom_key in [[1]]",
                        "custom_key == 1 garbage");
        for (String expression : expressions) {
            assertThrows(
                    OpenGaussMilvusException.class,
                    () -> FilterCompiler.compile(schema(), expression, Collections.emptyMap()));
        }
    }

    @Test
    public void enforcesNestingAndTokenBudgetsBeforeSqlExecution() {
        String nested =
                String.join("", Collections.nCopies(65, "("))
                        + "age == 1"
                        + String.join("", Collections.nCopies(65, ")"));
        assertThrows(
                OpenGaussMilvusException.class,
                () -> FilterCompiler.compile(schema(), nested, Collections.emptyMap()));
        String many = "custom_key in [" + String.join(",", Collections.nCopies(5000, "1")) + "]";
        assertThrows(
                OpenGaussMilvusException.class,
                () -> FilterCompiler.compile(schema(), many, Collections.emptyMap()));
    }

    @Test
    public void rejectsUnparenthesizedNotLikeTheNativeBaseline() {
        assertThrows(
                OpenGaussMilvusException.class,
                () -> FilterCompiler.compile(schema(), "not flag == true", Collections.emptyMap()));
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        FilterCompiler.compile(
                                schema(), "custom_key in [[1]]", Collections.emptyMap()));
    }

    @Test
    public void structuredPathsAndFunctionsKeepJsonTypesAndBindKeys() {
        CreateCollectionReq request =
                SchemaTest.request("structured_filter", DataType.Int64, false);
        request.getCollectionSchema().setEnableDynamicField(true);
        request.getCollectionSchema()
                .addField(
                        AddFieldReq.builder().fieldName("payload").dataType(DataType.JSON).build());
        request.getCollectionSchema()
                .addField(
                        AddFieldReq.builder()
                                .fieldName("numbers")
                                .dataType(DataType.Array)
                                .elementType(DataType.Int64)
                                .maxCapacity(4)
                                .build());
        CollectionDefinition definition = CollectionDefinition.fromRequest(request);
        SqlFilter result =
                FilterCompiler.compile(
                        definition,
                        "payload[\"value\"] == {value} and array_contains(numbers, 1) and"
                                + " array_length(numbers) >= 1",
                        Collections.<String, Object>singletonMap("value", 1L));
        assertFalse(result.sql().contains("value"));
        assertTrue(result.parameters().contains("value"));
        assertTrue(result.sql().contains("jsonb"));
        assertFalse(
                FilterCompiler.compile(
                                definition,
                                "custom_key == array_length(numbers)",
                                Collections.emptyMap())
                        .directKeyCount()
                        .isPresent());
        SqlFilter dynamic =
                FilterCompiler.compile(definition, "category == 'red'", Collections.emptyMap());
        assertTrue(dynamic.parameters().contains("category"));
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        FilterCompiler.compile(
                                definition, "numbers['key'] == 1", Collections.emptyMap()));
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        FilterCompiler.compile(
                                definition, "unknown_function(payload)", Collections.emptyMap()));
    }

    @Test
    public void scalarAndStructuredPredicatesShareTheTotalBindingBudget() {
        CreateCollectionReq request = SchemaTest.request("mixed_bind_budget", DataType.Int64, false);
        request.getCollectionSchema()
                .addField(AddFieldReq.builder().fieldName("payload").dataType(DataType.JSON).build());
        CollectionDefinition definition = CollectionDefinition.fromRequest(request);
        String expression = "custom_key in {ids} and json_contains(payload['nested'], 7)";
        SqlFilter allowed = FilterCompiler.compile(definition, expression,
                Collections.singletonMap("ids", Collections.nCopies(9997, 42L)));
        assertEquals(10000, allowed.parameters().size());
        assertEquals(Arrays.asList(42L, "nested", "nested", "7"),
                allowed.parameters().subList(9996, 10000));
        OpenGaussMilvusException rejected = assertThrows(OpenGaussMilvusException.class,
                () -> FilterCompiler.compile(definition, expression,
                        Collections.singletonMap("ids", Collections.nCopies(9998, 42L))));
        assertTrue(rejected.getMessage().contains("Filter binding budget exceeded"));
    }

    @Test
    public void structuredMembershipBindsKeysAndExactValuesInComparisonOrder() {
        String decimal = "0.1234567890123456789012345678";
        SqlFilter filter = FilterCompiler.compile(
                jsonSchema(),
                "payload['amount'] not in [9007199254740993, {threshold}]",
                Collections.singletonMap("threshold", new BigDecimal(decimal)));
        String equality = "(pg_catalog.jsonb_typeof((\"f103\" -> ?)) = "
                + "pg_catalog.jsonb_typeof(?::jsonb) AND (\"f103\" -> ?) = ?::jsonb)";
        assertEquals("(COALESCE(pg_catalog.jsonb_typeof((\"f103\" -> ?)) <> 'null', FALSE)"
                + " AND NOT (" + equality + " OR " + equality + "))", filter.sql());
        assertEquals(Arrays.asList(
                "amount",
                "amount", "9007199254740993", "amount", "9007199254740993",
                "amount", decimal, "amount", decimal), filter.parameters());
    }

    @Test
    public void jsonPathMembershipGuardsOnlyNegatedListsAndBindsInSqlOrder() {
        CollectionDefinition definition = jsonSchema();
        String present = "COALESCE(pg_catalog.jsonb_typeof((\"f103\" -> ?)) <> 'null', FALSE)";
        String equality = "(pg_catalog.jsonb_typeof((\"f103\" -> ?)) = "
                + "pg_catalog.jsonb_typeof(?::jsonb) AND (\"f103\" -> ?) = ?::jsonb)";
        SqlFilter empty = FilterCompiler.compile(definition, "payload[\"x\"] not in []", Collections.emptyMap());
        assertEquals("(" + present + ")", empty.sql());
        assertEquals(Collections.singletonList("x"), empty.parameters());

        SqlFilter excluded = FilterCompiler.compile(
                definition, "payload[\"x\"] not in [\"a\", \"b\"]", Collections.emptyMap());
        assertEquals("(" + present + " AND NOT (" + equality + " OR " + equality + "))", excluded.sql());
        assertEquals(Arrays.asList("x", "x", "\"a\"", "x", "\"a\"", "x", "\"b\"", "x", "\"b\""),
                excluded.parameters());

        SqlFilter none = FilterCompiler.compile(definition, "payload[\"x\"] in []", Collections.emptyMap());
        assertEquals("FALSE", none.sql());
        assertTrue(none.parameters().isEmpty());
        SqlFilter included = FilterCompiler.compile(definition, "payload[\"x\"] in [\"a\"]", Collections.emptyMap());
        assertEquals("(" + equality + ")", included.sql());
        assertEquals(Arrays.asList("x", "\"a\"", "x", "\"a\""), included.parameters());
    }

    @Test
    public void structuredMembershipEnforcesItsOwnTemplateListBudget() {
        CollectionDefinition definition = jsonSchema();
        SqlFilter filter = FilterCompiler.compile(definition, "payload in {items}",
                Collections.singletonMap("items", Collections.nCopies(256, true)));
        assertEquals(512, filter.parameters().size());
        OpenGaussMilvusException error = assertThrows(OpenGaussMilvusException.class,
                () -> FilterCompiler.compile(definition, "payload in {items}",
                        Collections.singletonMap("items", Collections.nCopies(257, true))));
        assertTrue(error.getMessage().contains("Membership exceeds its value budget"));
    }

    @Test
    public void rejectsNonFiniteStructuredTemplateValuesWithAdapterError() {
        assertThrows(
                OpenGaussMilvusException.class,
                () ->
                        FilterCompiler.compile(
                                jsonSchema(),
                                "payload[\"value\"] == {value}",
                                Collections.<String, Object>singletonMap("value", Double.NaN)));
    }

    @Test
    public void existsReturnsDefiniteBooleanForMissingKeysUnderNegation() {
        CreateCollectionReq request = SchemaTest.request("exists_coalesce", DataType.Int64, false);
        request.getCollectionSchema().setEnableDynamicField(true);
        request.getCollectionSchema()
                .addField(AddFieldReq.builder().fieldName("payload").dataType(DataType.JSON).build());
        CollectionDefinition definition = CollectionDefinition.fromRequest(request);

        SqlFilter positive = FilterCompiler.compile(
                definition, "EXISTS payload['k']", Collections.emptyMap());
        assertEquals(
                "COALESCE(pg_catalog.jsonb_typeof((\"f103\" -> ?)) <> 'null', FALSE)",
                positive.sql());
        assertEquals(Collections.singletonList("k"), positive.parameters());

        SqlFilter negated = FilterCompiler.compile(
                definition, "NOT (EXISTS payload['k'])", Collections.emptyMap());
        assertEquals(
                "(NOT COALESCE(pg_catalog.jsonb_typeof((\"f103\" -> ?)) <> 'null', FALSE))",
                negated.sql());
        assertEquals(Collections.singletonList("k"), negated.parameters());

        SqlFilter dynamicNegated = FilterCompiler.compile(
                definition, "NOT (EXISTS tag)", Collections.emptyMap());
        assertEquals(
                "(NOT COALESCE(pg_catalog.jsonb_typeof((\"_og_dynamic\" -> ?)) <> 'null', FALSE))",
                dynamicNegated.sql());
        assertEquals(Collections.singletonList("tag"), dynamicNegated.parameters());
    }

    @Test
    public void directDeletionCountsOnlyWholePrimaryKeySelections() {
        SqlFilter direct =
                FilterCompiler.compile(schema(), "custom_key in [1,99,99]", Collections.emptyMap());
        assertEquals(2L, direct.directKeyCount().getAsLong());
        assertEquals(
                1L,
                FilterCompiler.compile(schema(), "custom_key == 1", Collections.emptyMap())
                        .directKeyCount()
                        .getAsLong());
        assertFalse(
                FilterCompiler.compile(
                                schema(),
                                "custom_key in [1,99] and age > 5",
                                Collections.emptyMap())
                        .directKeyCount()
                        .isPresent());
    }

    private CollectionDefinition jsonSchema() {
        CreateCollectionReq request = SchemaTest.request("json_filter", DataType.Int64, false);
        request.getCollectionSchema()
                .addField(AddFieldReq.builder().fieldName("payload").dataType(DataType.JSON).build());
        return CollectionDefinition.fromRequest(request);
    }

    private CollectionDefinition schema() {
        CreateCollectionReq request = SchemaTest.request("filter", DataType.Int64, false);
        request.getCollectionSchema()
                .addField(
                        AddFieldReq.builder()
                                .fieldName("age")
                                .dataType(DataType.Int64)
                                .isNullable(true)
                                .build());
        request.getCollectionSchema()
                .addField(AddFieldReq.builder().fieldName("flag").dataType(DataType.Bool).build());
        return CollectionDefinition.fromRequest(request);
    }
}
