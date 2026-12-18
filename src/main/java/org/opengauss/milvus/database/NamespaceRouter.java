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

package org.opengauss.milvus.database;

import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.schema.Checks;

import java.util.function.Supplier;

/**
 * Freezes explicit or selected database routing across each complete public operation.
 *
 * @since 0.1.0
 */
public final class NamespaceRouter {
    private final JdbcSession session;
    private final DatabaseCatalog catalog;
    private volatile String selected = "default";

    /**
     * Registers per-transaction namespace validation without changing JDBC's physical database.
     *
     * @param session the serialized owner of the connection and routing lock
     */
    public NamespaceRouter(JdbcSession session) {
        this.session = session;
        catalog = new DatabaseCatalog(session);
        session.configureNamespaceResolver(catalog::resolve);
    }

    /**
     * Freezes the published route for queue admission without waiting for in-flight SQL.
     *
     * @param database optional explicit logical database
     * @return explicit or last successfully committed selection
     */
    public String snapshot(String database) {
        Checks.database(database);
        return effective(database);
    }

    private String effective(String database) {
        return database == null || database.isEmpty() ? selected : database;
    }

    /**
     * Executes a public operation with its explicit request override or current selection.
     *
     * @param database the optional explicit database name
     * @param operation the complete public operation
     * @param <T> the public response type
     * @return the result from the frozen namespace
     */
    public <T> T call(String database, Supplier<T> operation) {
        String frozen = snapshot(database);
        return session.route(frozen, operation);
    }

    /**
     * Executes a public operation that has no response in its frozen namespace.
     *
     * @param database the optional explicit database name
     * @param operation the complete public operation
     */
    public void run(String database, Runnable operation) {
        call(database, () -> {
            operation.run();
            return Boolean.TRUE;
        });
    }

    /**
     * Supplies the effective logical name while the complete operation owns its frozen context.
     *
     * @param database the optional request override
     * @param operation the operation receiving its frozen logical database name
     * @param <T> the response type
     * @return the operation result
     */
    public <T> T callWithName(String database, java.util.function.Function<String, T> operation) {
        String frozen = snapshot(database);
        return session.route(frozen, () -> operation.apply(frozen));
    }

    /**
     * Validates and commits the candidate namespace before replacing the selected route.
     *
     * @param database the new nonempty logical name
     * @throws InterruptedException if the switch's wait is interrupted before route changes
     */
    public void use(String database) throws InterruptedException {
        Checks.name(database);
        session.executeRoutedInterruptibly(
                database,
                () -> {
                    session.runInterruptibly(sql -> Boolean.TRUE);
                    selected = database;
                    return Boolean.TRUE;
                });
    }

    /**
     * Returns the selected route without exposing a partially completed switch.
     *
     * @return the current logical database name
     */
    public String current() {
        return session.route(selected, () -> selected);
    }

    /**
     * Returns the fixed root registry for database management operations.
     *
     * @return the owned root namespace catalog
     */
    public DatabaseCatalog catalog() {
        return catalog;
    }
}
