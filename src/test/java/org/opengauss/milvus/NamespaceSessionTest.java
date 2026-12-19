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

package org.opengauss.milvus;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

import org.junit.Test;
import org.opengauss.milvus.connection.JdbcSession;

import java.util.concurrent.atomic.AtomicInteger;

/**
 * Unit checks for routing-lock and failed-resolution cleanup, separate from real database acceptance.
 *
 * @since 0.1.0
 */
public class NamespaceSessionTest {
    @Test
    public void routeFreezesTransactionSchemaAndRestoresPhysicalContext() {
        try (JdbcSession session = TestConnections.session(ConnectionTest.source("routing_scope"), 5)) {
            String initial = session.getSchema();
            session.configureNamespaceResolver((sql, name) -> name);
            assertEquals(
                    "alpha", session.route("alpha", () -> session.run(sql -> session.getSchema())));
            assertEquals(initial, session.getSchema());
            assertEquals(
                    "beta", session.route("beta", () -> session.run(sql -> session.getSchema())));
            assertEquals(initial, session.getSchema());
        }
    }

    @Test
    public void failedResolutionAndNestedRouteNeverRunWorkOrLeakScope() {
        try (JdbcSession session = TestConnections.session(ConnectionTest.source("routing_failure"), 5)) {
            AtomicInteger calls = new AtomicInteger();
            session.configureNamespaceResolver(
                    (sql, name) -> {
                        throw new IllegalArgumentException("Missing namespace");
                    });
            String initial = session.getSchema();
            assertThrows(
                    IllegalArgumentException.class,
                    () ->
                            session.route(
                                    "missing", () -> session.run(sql -> calls.incrementAndGet())));
            assertEquals(0, calls.get());
            assertEquals(initial, session.getSchema());
            assertThrows(
                    OpenGaussMilvusException.class,
                    () -> session.route("outer", () -> session.route("inner", () -> 1)));
            assertEquals(initial, session.getSchema());
        }
    }

    @Test
    public void interruptedSwitchWaitDoesNotEnterTheRoute() {
        try (JdbcSession session = TestConnections.session(ConnectionTest.source("routing_interrupt"), 5)) {
            AtomicInteger calls = new AtomicInteger();
            Thread.currentThread().interrupt();
            try {
                assertThrows(
                        InterruptedException.class,
                        () -> session.routeInterruptibly("alpha", () -> calls.incrementAndGet()));
                assertEquals(0, calls.get());
            } finally {
                Thread.interrupted();
            }
        }
    }

    @Test
    public void missingInitialSchemaClosesTheRejectedOwnedConnection() throws Exception {
        java.sql.Connection owned = ConnectionTest.source("routing_no_schema").getConnection();
        java.sql.Connection missing =
                java.sql.Connection.class.cast(
                        java.lang.reflect.Proxy.newProxyInstance(
                                java.sql.Connection.class.getClassLoader(),
                                new Class<?>[] {java.sql.Connection.class},
                                (proxy, method, arguments) ->
                                        method.getName().equals("prepareStatement")
                                                && "SELECT current_schema()".equals(arguments[0])
                                                ? owned.prepareStatement("SELECT CAST(NULL AS VARCHAR)")
                                                : method.invoke(owned, arguments)));
        try {
            OpenGaussMilvusException rejected =
                    assertThrows(OpenGaussMilvusException.class, () -> TestConnections.session(missing, 5));
            assertEquals("3F000", rejected.getSqlState());
            org.junit.Assert.assertTrue(owned.isClosed());
        } finally {
            owned.close();
        }
    }
}
