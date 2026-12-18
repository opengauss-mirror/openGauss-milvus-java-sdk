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
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import org.junit.Test;
import org.opengauss.milvus.connection.JdbcSession;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.sql.Connection;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Statement;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Behavioral regression tests for the JDBC compatibility boundary.
 *
 * @since 0.1.0
 */
public class TransactionTest {
    @Test
    public void topLevelAutocommitRestoresTransactionsAfterSqlFailure() throws Exception {
        AtomicBoolean analyzed = new AtomicBoolean();
        try (Connection raw = ConnectionTest.source("top_level_analysis").getConnection();
                Connection traced = traceAnalyze(raw, analyzed);
                JdbcSession session = TestConnections.session(traced, 5)) {
            session.runTopLevel(sql -> {
                assertFalse(raw.getAutoCommit());
                return "ANALYZE";
            });
            assertTrue(analyzed.get());
            assertFalse(raw.getAutoCommit());
            analyzed.set(false);
            assertThrows(OpenGaussMilvusException.class, () -> session.runTopLevel(sql -> {
                org.opengauss.milvus.schema.Checks.require(false, "Unknown utility target");
                return "ANALYZE";
            }));
            assertFalse(analyzed.get());
            OpenGaussMilvusException failure = assertThrows(
                    OpenGaussMilvusException.class,
                    () -> session.runTopLevel(sql -> "NOT A SQL COMMAND"));
            assertEquals("not_started", failure.getCommitOutcome());
            assertFalse(raw.getAutoCommit());
            assertFalse(session.isClosed());
            session.run(sql -> sql.update("CREATE TABLE usable_after_analysis(id INTEGER)"));
        }
    }

    private Connection traceAnalyze(Connection raw, AtomicBoolean analyzed) {
        return Connection.class.cast(Proxy.newProxyInstance(
                getClass().getClassLoader(), new Class<?>[] {Connection.class},
                (proxy, method, arguments) -> {
                    if (method.getName().equals("prepareStatement") && "ANALYZE".equals(arguments[0])) {
                        assertTrue(raw.getAutoCommit());
                        analyzed.set(true);
                    }
                    // The session normally closes the proxy first. Its enclosing scope is a fallback.
                    if (method.getName().equals("close") && raw.isClosed()) {
                        return null;
                    }
                    try {
                        return method.invoke(raw, arguments);
                    } catch (InvocationTargetException failure) {
                        throw failure.getTargetException();
                    }
                }));
    }

    @Test
    public void databaseErrorRollsBackEarlierStatementAndPreservesSqlState() throws Exception {
        try (JdbcSession session = TestConnections.session(ConnectionTest.source("rollback"), 5)) {
            session.run(
                    sql -> {
                        sql.update("CREATE TABLE records(id INTEGER PRIMARY KEY)");
                        return null;
                    });
            try {
                session.run(
                        sql -> {
                            sql.update(
                                    "INSERT INTO records VALUES (?)",
                                    java.util.Collections.singletonList(9));
                            sql.update(
                                    "INSERT INTO records VALUES (?)",
                                    java.util.Collections.singletonList(9));
                            return null;
                        });
                fail("a duplicate second row must fail the entire operation");
            } catch (OpenGaussMilvusException expected) {
                assertEquals("23505", expected.getSqlState());
                assertEquals("rolled_back", expected.getCommitOutcome());
                assertFalse(expected.isRetryable());
            }
            assertEquals(
                    Long.valueOf(0),
                    session.run(
                            sql ->
                                    sql.query(
                                            "SELECT count(*) FROM records",
                                            rows -> {
                                                rows.next();
                                                return rows.getLong(1);
                                            })));
        }
    }

    @Test
    public void lostCommitAcknowledgementIsUnknownAndNeverReplayed() throws Exception {
        AtomicBoolean failCommit = new AtomicBoolean(false);
        try (Connection wrapped = uncertainCommitConnection(failCommit);
                JdbcSession session = TestConnections.session(wrapped, 5)) {
            session.run(
                    sql -> {
                        sql.update("CREATE TABLE committed_rows(id INTEGER)");
                        return null;
                    });
            failCommit.set(true);
            try {
                session.run(
                        sql -> {
                            sql.update(
                                    "INSERT INTO committed_rows VALUES (?)",
                                    java.util.Collections.singletonList(17));
                            return null;
                        });
                fail("the lost acknowledgement must not look like a rollback");
            } catch (OpenGaussMilvusException expected) {
                assertEquals("unknown", expected.getCommitOutcome());
                assertFalse(expected.isRetryable());
            }
            try {
                session.getServerVersion();
                fail("the uncertain session must not be reused");
            } catch (OpenGaussMilvusException expected) {
                assertEquals("not_started", expected.getCommitOutcome());
            }
            try (Connection observer = ConnectionTest.source("unknown_commit").getConnection();
                    Statement statement = observer.createStatement();
                    ResultSet rows =
                            statement.executeQuery("SELECT count(*) FROM committed_rows")) {
                rows.next();
                assertEquals(1, rows.getInt(1));
            }
        }
    }

    private Connection uncertainCommitConnection(AtomicBoolean failCommit) throws Exception {
        Connection real = ConnectionTest.source("unknown_commit").getConnection();
        return Connection.class.cast(
                Proxy.newProxyInstance(
                        getClass().getClassLoader(),
                        new Class<?>[] {Connection.class},
                        (proxy, method, args) -> {
                            try {
                                Object result = method.invoke(real, args);
                                if (method.getName().equals("commit") && failCommit.get()) {
                                    throw new SQLException(
                                            "acknowledgement lost after actual commit", "08006");
                                }
                                return result;
                            } catch (InvocationTargetException failure) {
                                throw failure.getTargetException();
                            }
                        }));
    }
}
