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

package org.opengauss.milvus.connection;

import org.opengauss.milvus.OpenGaussMilvusException;

import java.io.IOException;
import java.net.InetAddress;
import java.net.Socket;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.List;
import java.util.Properties;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

import javax.net.SocketFactory;

/**
 * Owns transports until a JDBC connection has been returned successfully.
 * This internal bridge retains the configured driver socket factory and certificate verification.
 *
 * @since 0.1.0
 */
public final class ConnectionSocketScope implements AutoCloseable {
    private static final String KEY = "opengaussMilvusSocketScope";
    private static final ConcurrentHashMap<String, ConnectionSocketScope> PENDING =
            new ConcurrentHashMap<>();

    private final String token = UUID.randomUUID().toString();
    private final SocketFactory delegate;
    private final List<Socket> sockets = new ArrayList<>();
    private long dialThread;
    private Socket successfulDial;
    private boolean hasParallelDial;
    private boolean isTransferred;
    private boolean isClosed;

    private ConnectionSocketScope(SocketFactory delegate) {
        this.delegate = delegate;
    }

    /**
     * Resolves the original factory before installing the connection-local tracking bridge.
     *
     * @param properties transient driver settings to wrap
     * @return the attempt owner, which must be closed
     * @throws SQLException if the configured socket factory cannot be resolved
     */
    public static ConnectionSocketScope open(Properties properties) throws SQLException {
        if (Factory.class.getName().equals(properties.getProperty("socketFactory"))) {
            throw new SQLException("An internal SDK socket bridge cannot be configured", "08006");
        }
        Properties original = new Properties();
        original.putAll(properties);
        SocketFactory delegate = org.opengauss.core.SocketFactoryFactory.getSocketFactory(original);
        ConnectionSocketScope scope = new ConnectionSocketScope(delegate);
        PENDING.put(scope.token, scope);
        properties.setProperty(KEY, scope.token);
        properties.setProperty("socketFactory", Factory.class.getName());
        return scope;
    }

    /**
     * Transfers already-created transports to the returned JDBC connection and its cancellation path.
     *
     * @throws SQLException when simultaneous main dials have no unambiguous successful owner
     */
    public synchronized void transfer() throws SQLException {
        if (isClosed) {
            throw new IllegalStateException("The connection attempt has already ended");
        }
        if (hasParallelDial) {
            throw new SQLException("Concurrent main connection dialing is not supported", "0A000");
        }
        isTransferred = true;
        releaseSockets(successfulDial);
        sockets.clear();
        successfulDial = null;
    }

    private synchronized Socket track(Socket socket) throws IOException {
        if (isTransferred) {
            return socket;
        }
        if (isClosed) {
            socket.close();
            throw new IOException("The connection attempt has already ended");
        }
        long thread = Thread.currentThread().getId();
        if (dialThread == 0L) {
            dialThread = thread;
        }
        if (dialThread == thread) {
            successfulDial = socket;
        } else {
            hasParallelDial = true;
        }
        sockets.add(socket);
        return socket;
    }

    /**
     * Releases only failed attempt transports; successful connections retain their normal ownership.
     */
    @Override
    public synchronized void close() {
        PENDING.remove(token, this);
        isClosed = true;
        releaseSockets(null);
        sockets.clear();
    }

    private void releaseSockets(Socket retained) {
        OpenGaussMilvusException failure = null;
        for (Socket socket : sockets) {
            if (socket == retained) {
                continue;
            }
            try {
                socket.close();
            } catch (IOException ignored) {
                // Continue releasing abandoned transports on the normal I/O failure path.
            } catch (RuntimeException problem) {
                // A configured SocketFactory controls the Socket.close implementation.
                OpenGaussMilvusException diagnostic = JdbcDiagnostics.failure(
                        "JDBC socket cleanup failed", problem, "not_started");
                if (failure == null) {
                    failure = diagnostic;
                } else {
                    failure.addSuppressed(diagnostic);
                }
            }
        }
        if (failure != null) {
            throw failure;
        }
    }

    /** Driver-reflective internal factory; applications should configure their original factory. */
    public static final class Factory extends SocketFactory {
        private final ConnectionSocketScope scope;

        /**
         * Looks up the transient attempt even when the driver uses a separate login thread.
         *
         * @param properties settings carrying the non-secret attempt token
         * @throws SQLException if the attempt has already ended
         */
        public Factory(Properties properties) throws SQLException {
            scope = PENDING.get(properties.getProperty(KEY, ""));
            if (scope == null) {
                throw new SQLException("The SDK connection attempt has already ended", "08006");
            }
        }

        @Override
        public Socket createSocket() throws IOException {
            return scope.track(scope.delegate.createSocket());
        }

        @Override
        public Socket createSocket(String host, int port) throws IOException {
            return scope.track(scope.delegate.createSocket(host, port));
        }

        @Override
        public Socket createSocket(InetAddress address, int port) throws IOException {
            return scope.track(scope.delegate.createSocket(address, port));
        }

        @Override
        public Socket createSocket(String host, int port, InetAddress local, int localPort)
                throws IOException {
            return scope.track(scope.delegate.createSocket(host, port, local, localPort));
        }

        @Override
        public Socket createSocket(InetAddress address, int port, InetAddress local, int localPort)
                throws IOException {
            return scope.track(scope.delegate.createSocket(address, port, local, localPort));
        }
    }
}
