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

import org.h2.jdbcx.JdbcDataSource;
import org.opengauss.milvus.TestConnections;
import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.schema.CollectionDefinition;

import java.lang.reflect.Proxy;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.function.Supplier;

import javax.sql.DataSource;

/**
 * Shared offline SQL stub for vector writer, deleter, upserter, and search unit tests.
 *
 * @since 0.1.0
 */
final class VectorSqlStubs {
    private static final Object ABSENT = Optional.empty().orElse(null);

    private VectorSqlStubs() {
    }

    static final class RecordedSql {
        final String sql;
        final List<Object> bindings;

        RecordedSql(String sql, List<Object> bindings) {
            this.sql = sql;
            this.bindings = bindings;
        }
    }

    static final class Harness {
        private final AtomicReference<Supplier<Optional<CollectionDefinition>>> catalogState =
                new AtomicReference<>(Optional::empty);
        private final AtomicReference<String> indexesJson = new AtomicReference<>("{}");
        private final AtomicReference<SQLException> rollbackFailure = new AtomicReference<>();
        private final AtomicReference<Boolean> legacyLoaded = new AtomicReference<>(Boolean.TRUE);
        private final AtomicReference<Consumer<String>> onLock = new AtomicReference<>(sql -> { });
        private final AtomicReference<Function<RecordedSql, List<Object[]>>> rowsProvider =
                new AtomicReference<>(recorded -> Collections.emptyList());
        private final List<RecordedSql> executed = Collections.synchronizedList(new ArrayList<>());

        Harness collection(CollectionDefinition definition) {
            catalogState.set(() -> Optional.ofNullable(definition));
            return this;
        }

        Harness collectionSupplier(Supplier<Optional<CollectionDefinition>> supplier) {
            catalogState.set(supplier);
            return this;
        }

        Harness indexes(String json) {
            indexesJson.set(json);
            return this;
        }

        Harness loaded(boolean isLoaded) {
            legacyLoaded.set(isLoaded);
            return this;
        }

        Harness onLock(Consumer<String> listener) {
            onLock.set(listener);
            return this;
        }

        Harness rowsProvider(Function<RecordedSql, List<Object[]>> provider) {
            rowsProvider.set(provider);
            return this;
        }

        List<RecordedSql> executed() {
            return new ArrayList<>(executed);
        }

        void failNextRollback(SQLException failure) {
            rollbackFailure.set(failure);
        }

        JdbcSession openSession(String dbName) {
            return TestConnections.session(dataSource(dbName), 10, "public");
        }

        DataSource dataSource(String dbName) {
            JdbcDataSource base = new JdbcDataSource();
            base.setURL("jdbc:h2:mem:" + dbName + ";DB_CLOSE_DELAY=-1");
            return TestConnections.interceptDataSource(
                    base,
                    (raw, index) -> TestConnections.interceptConnection(raw, (conn, method, args) -> {
                        if ("rollback".equals(method.getName())) {
                            SQLException failure = rollbackFailure.getAndSet(null);
                            if (failure != null) {
                                throw failure;
                            }
                        }
                        if ("prepareStatement".equals(method.getName()) && !args.isEmpty()
                                && args.get(0) instanceof String) {
                            return stubStatement((String) args.get(0));
                        }
                        if ("isWrapperFor".equals(method.getName()) && !args.isEmpty()
                                && org.opengauss.PGConnection.class.equals(args.get(0))) {
                            return Boolean.FALSE;
                        }
                        return TestConnections.DELEGATE;
                    }));
        }

        private PreparedStatement stubStatement(String sql) {
            List<Object> bindings = new ArrayList<>();
            return PreparedStatement.class.cast(Proxy.newProxyInstance(
                    VectorSqlStubs.class.getClassLoader(),
                    new Class<?>[] {PreparedStatement.class},
                    (proxy, method, args) -> {
                        String name = method.getName();
                        if ("setObject".equals(name) && args != null && args.length >= 2
                                && args[0] instanceof Integer) {
                            int position = ((Integer) args[0]).intValue();
                            while (bindings.size() < position) {
                                bindings.add(null);
                            }
                            bindings.set(position - 1, args[1]);
                            return ABSENT;
                        }
                        if ("isWrapperFor".equals(name)) {
                            return Boolean.FALSE;
                        }
                        if ("executeUpdate".equals(name)) {
                            RecordedSql recorded = new RecordedSql(sql, new ArrayList<>(bindings));
                            executed.add(recorded);
                            if (sql.startsWith("LOCK TABLE ")) {
                                onLock.get().accept(sql);
                            }
                            return 1;
                        }
                        if ("executeQuery".equals(name)) {
                            RecordedSql recorded = new RecordedSql(sql, new ArrayList<>(bindings));
                            executed.add(recorded);
                            return resultSetFor(recorded);
                        }
                        return defaultValue(method.getReturnType()).orElse(ABSENT);
                    }));
        }

        private ResultSet resultSetFor(RecordedSql recorded) {
            String sql = recorded.sql;
            List<Object[]> rows;
            if (sql.contains("pg_catalog.pg_settings")) {
                rows = Collections.singletonList(new Object[] {30000L, "ms"});
            } else if (sql.contains("pg_advisory_xact_lock")) {
                rows = Collections.singletonList(new Object[] {""});
            } else if (sql.contains("c.relkind, obj_description(c.oid,'pg_class')")) {
                Object relation = recorded.bindings.size() >= 2 ? recorded.bindings.get(1) : null;
                rows = "_og_milvus_collections".equals(relation)
                        ? Collections.singletonList(
                                new Object[] {"r", "og_milvus:v1:catalog:collections"})
                        : Collections.emptyList();
            } else if (sql.contains("SELECT definition,physical_name") && sql.contains("_og_milvus_collections")) {
                Optional<CollectionDefinition> current = catalogState.get().get();
                rows = current.isPresent()
                        ? Collections.singletonList(new Object[] {current.get().toJson(), current.get().getTableName(),
                                current.get().getName(), current.get().partitionNames().stream()
                                        .anyMatch(current.get()::partitionLoaded)})
                        : Collections.emptyList();
            } else if (sql.contains("SELECT oid::bigint FROM pg_catalog.pg_class WHERE oid=")) {
                rows = Collections.singletonList(new Object[] {12L});
            } else if (sql.startsWith("SELECT attname,pg_catalog.format_type")) {
                rows = java.util.Arrays.asList(
                        new Object[] {"_og_row_id", "bigint", true}, new Object[] {"_og_dynamic", "jsonb", true},
                        new Object[] {"_og_partition", "text", true}, new Object[] {"_og_deleted", "boolean", true},
                        new Object[] {"f100", "bigint", true}, new Object[] {"f101", "vector(2)", true},
                        new Object[] {"f102", "text", true});
            } else if (sql.contains("SELECT indexes FROM ") && sql.contains("_og_milvus_collections")) {
                rows = Collections.singletonList(new Object[] {indexesJson.get()});
            } else if (sql.contains("SELECT loaded FROM ") && sql.contains("_og_milvus_collections")) {
                rows = Collections.singletonList(new Object[] {legacyLoaded.get()});
            } else if (sql.contains("SELECT pg_catalog.set_config")) {
                rows = Collections.singletonList(new Object[] {""});
            } else {
                rows = rowsProvider.get().apply(recorded);
            }
            return stubResultSet(rows);
        }
    }

    static ResultSet stubResultSet(List<Object[]> rows) {
        int[] cursor = {-1};
        boolean[] lastWasNull = {false};
        return ResultSet.class.cast(Proxy.newProxyInstance(
                VectorSqlStubs.class.getClassLoader(),
                new Class<?>[] {ResultSet.class},
                (proxy, method, args) -> {
                    String name = method.getName();
                    if ("next".equals(name)) {
                        cursor[0]++;
                        return cursor[0] < rows.size();
                    }
                    if ("wasNull".equals(name)) {
                        return lastWasNull[0];
                    }
                    if (args != null && args.length == 1 && args[0] instanceof Integer
                            && name.startsWith("get")) {
                        Object value = rows.get(cursor[0])[((Integer) args[0]).intValue() - 1];
                        lastWasNull[0] = value == null;
                        return readColumnValue(name, value).orElse(ABSENT);
                    }
                    return defaultValue(method.getReturnType()).orElse(ABSENT);
                }));
    }

    private static Optional<Object> readColumnValue(String getterName, Object raw) {
        if (raw == null) {
            return defaultForGetter(getterName);
        }
        switch (getterName) {
            case "getString":
                return Optional.of(raw.toString());
            case "getLong":
                return Optional.of(raw instanceof Number ? ((Number) raw).longValue() : 0L);
            case "getInt":
                return Optional.of(raw instanceof Number ? ((Number) raw).intValue() : 0);
            case "getDouble":
                return Optional.of(raw instanceof Number ? ((Number) raw).doubleValue() : 0.0D);
            case "getBoolean":
                return Optional.of(Boolean.TRUE.equals(raw));
            default:
                return Optional.of(raw);
        }
    }

    private static Optional<Object> defaultForGetter(String getterName) {
        switch (getterName) {
            case "getLong":
                return Optional.of(0L);
            case "getInt":
                return Optional.of(0);
            case "getDouble":
                return Optional.of(0.0D);
            case "getBoolean":
                return Optional.of(Boolean.FALSE);
            default:
                return Optional.empty();
        }
    }

    private static Optional<Object> defaultValue(Class<?> type) {
        if (type == boolean.class) {
            return Optional.of(Boolean.FALSE);
        }
        if (type == int.class) {
            return Optional.of(0);
        }
        if (type == long.class) {
            return Optional.of(0L);
        }
        if (type == double.class) {
            return Optional.of(0.0D);
        }
        return Optional.empty();
    }
}
