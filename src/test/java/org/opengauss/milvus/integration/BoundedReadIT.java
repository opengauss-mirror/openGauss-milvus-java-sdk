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

package org.opengauss.milvus.integration;

import org.opengauss.milvus.TestConnections;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.connection.JdbcSession;

import java.sql.Connection;
import java.sql.Statement;

/**
 * Verifies one real request budget and restoration of stricter database timeout settings.
 *
 * @since 0.1.0
 */
public class BoundedReadIT {
    @Test
    public void twoRealStatementsShareOneBudgetAndRollbackRestoresTheBaseline() throws Exception {
        try (JdbcSession session = TestConnections.session(IntegrationSupport.observer(), 1)) {
            String before = timeout(session);
            OpenGaussMilvusException failure =
                    assertThrows(OpenGaussMilvusException.class, () -> twoSleeps(session));
            assertEquals("57014", failure.getSqlState());
            assertEquals("rolled_back", failure.getCommitOutcome());
            assertEquals(before, timeout(session));
            assertEquals(
                    Long.valueOf(1),
                    session.run(
                            sql ->
                                    sql.query(
                                            "SELECT 1",
                                            rows -> {
                                                rows.next();
                                                return rows.getLong(1);
                                            })));
        }
    }

    @Test
    public void aStricterDatabaseTimeoutIsNeverExtendedByTheSdkBudget() throws Exception {
        Connection owned = IntegrationSupport.observer();
        try (Statement configuration = owned.createStatement()) {
            configuration.execute("SET statement_timeout=120");
        }
        try (JdbcSession session = TestConnections.session(owned, 3)) {
            String before = timeout(session);
            OpenGaussMilvusException failure =
                    assertThrows(
                            OpenGaussMilvusException.class,
                            () ->
                                    session.runBounded(
                                            sql ->
                                                    sql.query(
                                                            "SELECT pg_sleep(0.4)",
                                                            rows -> Boolean.TRUE)));
            assertEquals("57014", failure.getSqlState());
            assertEquals(before, timeout(session));
        }
    }

    private static Boolean twoSleeps(JdbcSession session) {
        return session.runBounded(
                sql -> {
                    sql.query("SELECT pg_sleep(0.65)", rows -> Boolean.TRUE);
                    sql.query("SELECT pg_sleep(0.65)", rows -> Boolean.TRUE);
                    return Boolean.TRUE;
                });
    }

    private static String timeout(JdbcSession session) {
        return session.run(
                sql ->
                        sql.query(
                                "SHOW statement_timeout",
                                rows -> {
                                    rows.next();
                                    return rows.getString(1);
                                }));
    }
}
