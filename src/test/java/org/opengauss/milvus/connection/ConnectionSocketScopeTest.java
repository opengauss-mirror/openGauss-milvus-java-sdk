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

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.util.Properties;

import javax.net.SocketFactory;

/**
 * Real sockets prove failed and late connection attempts release their own transports.
 *
 * @since 0.1.0
 */
public class ConnectionSocketScopeTest {
    @Test
    public void failedAttemptClosesCreatedSocketsAndRejectsLateCreation() throws Exception {
        Properties properties = new Properties();
        Socket socket = null;
        try {
            SocketFactory factory;
            try (ConnectionSocketScope scope = ConnectionSocketScope.open(properties)) {
                factory = org.opengauss.core.SocketFactoryFactory.getSocketFactory(properties);
                socket = factory.createSocket();
                socket.bind(new InetSocketAddress("127.0.0.1", 0));
                assertFalse(socket.isClosed());
            }
            assertTrue(socket.isClosed());
            assertThrows(IOException.class, factory::createSocket);
        } finally {
            if (socket != null) {
                socket.close();
            }
        }
    }

    @Test
    public void successfulTransferPreservesConnectionAndLaterCancellationSockets() throws Exception {
        Properties properties = new Properties();
        Socket socket = null;
        try {
            SocketFactory factory;
            try (ConnectionSocketScope scope = ConnectionSocketScope.open(properties)) {
                factory = org.opengauss.core.SocketFactoryFactory.getSocketFactory(properties);
                socket = factory.createSocket();
                socket.bind(new InetSocketAddress("127.0.0.1", 0));
                scope.transfer();
            }
            assertFalse(socket.isClosed());
            try (Socket cancellation = factory.createSocket()) {
                cancellation.bind(new InetSocketAddress("127.0.0.1", 0));
                assertFalse(cancellation.isClosed());
            }
        } finally {
            if (socket != null) {
                socket.close();
            }
        }
    }
}
