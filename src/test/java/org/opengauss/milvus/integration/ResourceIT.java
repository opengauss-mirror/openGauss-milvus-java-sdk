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

import static org.junit.Assert.assertEquals;

import org.junit.Test;
import org.opengauss.milvus.OpenGaussMilvusClient;

import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.util.UUID;

/**
 * Real-backend connection ownership and repeated-close verification.
 *
 * @since 0.1.0
 */
public class ResourceIT {
    @Test
    public void closeReleasesBothActualDatabaseSessions() throws Exception {
        String applicationName = "resource_it_" + UUID.randomUUID();
        try (Connection observer = IntegrationSupport.observer()) {
            long before = sessions(observer, applicationName);
            assertEquals(0L, before);
            try (OpenGaussMilvusClient first = IntegrationSupport.client(applicationName);
                    OpenGaussMilvusClient second = IntegrationSupport.client(applicationName)) {
                assertEquals(before + 2, sessions(observer, applicationName));
                first.close();
                second.close();
                first.close();
                second.close();
                long remaining = sessions(observer, applicationName);
                for (int attempt = 0; remaining != 0 && attempt < 50; attempt++) {
                    Thread.sleep(20);
                    remaining = sessions(observer, applicationName);
                }
                assertEquals(0L, remaining);
            }
        }
    }

    private long sessions(Connection observer, String applicationName) throws Exception {
        try (PreparedStatement statement = observer.prepareStatement(
                "SELECT count(*) FROM pg_catalog.pg_stat_activity WHERE usename=current_user"
                        + " AND datname=current_database() AND application_name=?")) {
            statement.setString(1, applicationName);
            try (ResultSet rows = statement.executeQuery()) {
                rows.next();
                return rows.getLong(1);
            }
        }
    }
}
