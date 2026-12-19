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
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.fail;

import org.h2.jdbcx.JdbcDataSource;
import org.junit.Test;

import java.io.DataInputStream;
import java.lang.reflect.Proxy;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.sql.Connection;
import java.util.Properties;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;

import javax.sql.DataSource;

/**
 * Behavioral regression tests for the JDBC compatibility boundary.
 *
 * @since 0.1.0
 */
public class ConnectionTest {
    static JdbcDataSource source(String name) {
        JdbcDataSource source = new JdbcDataSource();
        source.setURL("jdbc:h2:mem:" + name + ";DB_CLOSE_DELAY=-1");
        return source;
    }

    @Test
    public void emptyInsertMatchesOfficialNoOpAndStillRejectsClosedClient() throws Exception {
        OpenGaussMilvusClient client = TestConnections.client(source("empty_insert"));
        io.milvus.v2.service.vector.request.InsertReq request =
                io.milvus.v2.service.vector.request.InsertReq.builder()
                        .collectionName("not_created")
                        .data(java.util.Collections.emptyList())
                        .build();
        try {
            assertEquals(0, client.insert(request).getInsertCnt());
            assertTrue(client.insert(request).getPrimaryKeys().isEmpty());
        } finally {
            client.close();
        }
        try {
            client.insert(request);
            fail("closed client must reject empty insert");
        } catch (OpenGaussMilvusException expected) {
            assertEquals("not_started", expected.getCommitOutcome());
        }
    }

    @Test
    public void emptyUpsertMatchesOfficialNoOpAndStillRejectsClosedClient() throws Exception {
        OpenGaussMilvusClient client = TestConnections.client(source("empty_upsert"));
        io.milvus.v2.service.vector.request.UpsertReq request =
                io.milvus.v2.service.vector.request.UpsertReq.builder()
                        .collectionName("not_created")
                        .data(java.util.Collections.emptyList())
                        .build();
        try {
            assertEquals(0, client.upsert(request).getUpsertCnt());
            assertTrue(client.upsert(request).getPrimaryKeys().isEmpty());
        } finally {
            client.close();
        }
        try {
            client.upsert(request);
            fail("closed client must reject empty upsert");
        } catch (OpenGaussMilvusException expected) {
            assertEquals("not_started", expected.getCommitOutcome());
        }
    }

    @Test
    public void closeReleasesOwnedConnectionWithoutClosingDataSource() throws Exception {
        JdbcDataSource source = source("ownership");
        OpenGaussMilvusClient client = TestConnections.client(source);
        assertFalse(client.isClosed());
        assertFalse(client.getServerVersion().isEmpty());
        client.close();
        client.close();
        assertTrue(client.isClosed());
        try {
            client.getServerVersion();
            fail("closed client must reject calls");
        } catch (OpenGaussMilvusException expected) {
            assertEquals("not_started", expected.getCommitOutcome());
        }
        try (Connection next = source.getConnection()) {
            assertFalse(next.isClosed());
        }
    }

    @Test
    public void jdbcConfigurationPreservesTheRedactedStartupTransportCause() throws Exception {
        try (java.net.ServerSocket server = new java.net.ServerSocket(0, 1,
                java.net.InetAddress.getByName("127.0.0.1"))) {
            ExecutorService peer = new ThreadPoolExecutor(1, 1, 0L, TimeUnit.MILLISECONDS, new LinkedBlockingQueue<>());
            server.setSoTimeout(3000);
            java.util.concurrent.Future<?> accept = peer.submit(() -> {
                try (java.net.Socket connection = server.accept();
                        DataInputStream startup = new DataInputStream(connection.getInputStream())) {
                    connection.setSoTimeout(3000);
                    int messageLength = startup.readInt();
                    assertTrue(messageLength >= 8 && messageLength <= 8192);
                    startup.readFully(new byte[messageLength - Integer.BYTES]);
                }
                return null;
            });
            try {
                JdbcConnectionConfig config = JdbcConnectionConfig.builder()
                        .url("jdbc:opengauss://127.0.0.1:" + server.getLocalPort() + "/test")
                        .user("private-user").password("private-password".toCharArray())
                        .driverProperty("sslmode", "disable").driverProperty("loggerLevel", "OFF")
                        .connectTimeoutSeconds(2).queryTimeoutSeconds(1).build();
                OpenGaussMilvusException failure = org.junit.Assert.assertThrows(
                        OpenGaussMilvusException.class, () -> TestConnections.client(config));
                assertEquals(io.milvus.v2.exception.ErrorCode.CLIENT_ERROR, failure.getErrorCode());
                assertEquals("not_started", failure.getCommitOutcome());
                assertTrue(failure.getSqlState().startsWith("08"));
                Throwable cause = failure.getCause();
                assertTrue(cause instanceof java.sql.SQLException);
                assertTrue(cause.getCause() instanceof java.io.EOFException);
                assertFalse(cause.getCause().getMessage().contains("private"));
            } finally {
                try {
                    accept.get(3, java.util.concurrent.TimeUnit.SECONDS);
                } finally {
                    peer.shutdownNow();
                }
            }
        }
    }

    @Test
    public void timedOutFirstDataSourceBorrowClosesItsLateConnection() throws Exception {
        CountDownLatch borrowing = new CountDownLatch(1);
        CountDownLatch releaseBorrow = new CountDownLatch(1);
        CountDownLatch closed = new CountDownLatch(1);
        ExecutorService caller = new ThreadPoolExecutor(1, 1, 0L, TimeUnit.MILLISECONDS, new LinkedBlockingQueue<>());
        try (Connection raw = source("late_first_connection").getConnection()) {
            Connection late = Connection.class.cast(Proxy.newProxyInstance(getClass().getClassLoader(),
                    new Class<?>[] {Connection.class}, (proxy, method, args) -> {
                        try {
                            Object result = method.invoke(raw, args);
                            if (method.getName().equals("close")) {
                                closed.countDown();
                            }
                            return result;
                        } catch (java.lang.reflect.InvocationTargetException failure) {
                            throw failure.getCause();
                        }
                    }));
            DataSource source = DataSource.class.cast(Proxy.newProxyInstance(getClass().getClassLoader(),
                    new Class<?>[] {DataSource.class}, (proxy, method, args) -> {
                        assertEquals("getConnection", method.getName());
                        borrowing.countDown();
                        while (true) {
                            try {
                                if (!releaseBorrow.await(4, TimeUnit.SECONDS)) {
                                    throw new AssertionError("First borrow was not released");
                                }
                                return late;
                            } catch (InterruptedException ignored) {
                                // Arbitrary pools can ignore interruption during a borrow.
                            }
                        }
                    }));
            try {
                Future<OpenGaussMilvusException> result = caller.submit(() -> org.junit.Assert.assertThrows(
                        OpenGaussMilvusException.class, () -> TestConnections.client(source, 1)));
                assertTrue(borrowing.await(2, TimeUnit.SECONDS));
                OpenGaussMilvusException failure = result.get(3, TimeUnit.SECONDS);
                assertEquals("HYT00", failure.getSqlState());
                assertEquals("not_started", failure.getCommitOutcome());
                assertFalse(raw.isClosed());
            } finally {
                releaseBorrow.countDown();
            }
            assertTrue(closed.await(2, TimeUnit.SECONDS));
            assertTrue(raw.isClosed());
        } finally {
            caller.shutdownNow();
        }
    }

    @Test
    public void fractionalDriverLoginTimeoutClosesStalledHandshakeSocket() throws Exception {
        ExecutorService peer = new ThreadPoolExecutor(1, 1, 0L, TimeUnit.MILLISECONDS, new LinkedBlockingQueue<>());
        try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName("127.0.0.1"))) {
            server.setSoTimeout(3000);
            JdbcConnectionConfig config = JdbcConnectionConfig.builder()
                    .url("jdbc:opengauss://127.0.0.1:" + server.getLocalPort() + "/test")
                    .driverProperty("sslmode", "disable")
                    .driverProperty("loggerLevel", "OFF")
                    .driverProperty("loginTimeout", "0.75")
                    .connectTimeoutSeconds(5)
                    .queryTimeoutSeconds(5)
                    .build();
            Future<Integer> socketEnd = readStartupUntilSocketCloses(peer, server);
            OpenGaussMilvusException failure = org.junit.Assert.assertThrows(
                    OpenGaussMilvusException.class, () -> TestConnections.client(config));
            assertEquals("08001", failure.getSqlState());
            assertEquals("not_started", failure.getCommitOutcome());
            assertEquals(Integer.valueOf(-1), socketEnd.get(3, TimeUnit.SECONDS));
        } finally {
            peer.shutdownNow();
        }
    }

    private static Future<Integer> readStartupUntilSocketCloses(ExecutorService peer, ServerSocket server) {
        return peer.submit(() -> {
            try (Socket connection = server.accept();
                    DataInputStream startup = new DataInputStream(connection.getInputStream())) {
                connection.setSoTimeout(2500);
                int messageLength = startup.readInt();
                assertTrue(messageLength >= 8 && messageLength <= 8192);
                startup.readFully(new byte[messageLength - Integer.BYTES]);
                return startup.read();
            }
        });
    }

    @Test
    public void configurationCopiesSecretsAndDoesNotRenderThem() {
        char[] sensitiveInput = "private-value".toCharArray();
        JdbcConnectionConfig config =
                JdbcConnectionConfig.builder()
                        .url("jdbc:opengauss://localhost:15432/demo")
                        .user("demo")
                        .password(sensitiveInput)
                        .build();
        sensitiveInput[0] = 'X';
        Properties properties = config.connectionProperties();
        assertEquals("private-value", properties.getProperty("password"));
        properties.setProperty("password", "changed");
        assertEquals("private-value", config.connectionProperties().getProperty("password"));
        assertFalse(config.toString().contains("private-value"));
        assertFalse(config.toString().contains("demo"));
    }

    @Test
    public void nativeConfigurationKeepsTlsAndFreezesOnlyTrackerKeys() {
        JdbcConnectionConfig config = JdbcConnectionConfig.builder().url("jdbc:opengauss://localhost/demo")
                .user("private-user").password("private-value".toCharArray())
                .driverProperty("sslmode", "verify-full").driverProperty("sslrootcert", "root.crt")
                .driverProperty("sslcert", "client.crt").driverProperty("sslkey", "client.key")
                .driverProperty("targetServerType", "master").driverProperty("prepareThreshold", "3")
                .driverProperty("sslfactory", "org.opengauss.ssl.LibPQFactory")
                .driverProperty("sslhostnameverifier", "org.opengauss.ssl.PGjdbcHostnameVerifier").build();
        assertEquals("verify-full", config.connectionProperties().getProperty("sslmode"));
        assertEquals("3", config.connectionProperties().getProperty("prepareThreshold"));
        Properties tracking = config.trackingProperties();
        assertEquals(1, tracking.size());
        assertEquals("master", tracking.getProperty("targetServerType"));
        tracking.clear();
        assertEquals("master", config.trackingProperties().getProperty("targetServerType"));
    }

    @Test
    public void nativeConfigurationRejectsExtraTransportAndReplayFeatures() {
        for (String key : new String[] {"socketFactory", "sslFactory", "enableATF", "enableStatementLoadBalance"}) {
            assertThrows(IllegalArgumentException.class,
                    () -> JdbcConnectionConfig.builder().driverProperty(key, "true"));
        }
        assertThrows(IllegalArgumentException.class,
                () -> JdbcConnectionConfig.builder().driverProperty("enable_ce", "1"));
        JdbcConnectionConfig.builder().driverProperty("enable_ce", "0").driverProperty("enableATF", "false");
    }

    @Test
    public void rejectsCredentialsEmbeddedInJdbcUrl() {
        try {
            JdbcConnectionConfig.builder().url("jdbc:opengauss://user@localhost/demo").build();
            fail("URL credentials would leak in JDBC diagnostics");
        } catch (IllegalArgumentException expected) {
            assertFalse(expected.getMessage().contains("user@"));
        }
    }

    @Test
    public void rejectsOptionsInJdbcUrl() {
        try {
            JdbcConnectionConfig.builder()
                    .url("jdbc:opengauss://localhost/demo?sslmode=require")
                    .build();
            fail("driver options belong in the separate properties");
        } catch (IllegalArgumentException expected) {
            assertFalse(expected.getMessage().contains("sslmode=require"));
        }
    }
}
