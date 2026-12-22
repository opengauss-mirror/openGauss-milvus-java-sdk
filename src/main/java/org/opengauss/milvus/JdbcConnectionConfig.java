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

import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Locale;
import java.util.Properties;
import java.util.regex.Pattern;

/**
 * JDBC physical connection settings. Milvus URI and token are not JDBC credentials.
 *
 * @since 0.1.0
 */
public final class JdbcConnectionConfig {
    private static final Pattern SEARCH_PATH_OPTION =
            Pattern.compile("(?:^|\\s)(?:-c\\s*|--)search[_-]path=", Pattern.CASE_INSENSITIVE);

    /** Default maximum main pool connections per client instance. */
    public static final int DEFAULT_MAX_CONNECTIONS = 16;

    /** Default bounded waiting queue capacity for asynchronous read operations. */
    public static final int DEFAULT_ASYNC_QUEUE_CAPACITY = 32;

    private final String url;
    private final String user;
    private final char[] credentialChars;
    private final int connectTimeoutSeconds;
    private final int queryTimeoutSeconds;
    private final Properties driverProperties;
    private final WriteOptions writeOptions;
    private final String rootSchema;
    private final int maxConnections;
    private final int asyncQueueCapacity;

    private JdbcConnectionConfig(Builder builder) {
        validateUrl(builder.url);
        if (builder.connectTimeoutSeconds < 1 || builder.queryTimeoutSeconds < 1) {
            throw new IllegalArgumentException("JDBC timeouts must be positive seconds");
        }
        if (builder.maxConnections < 1) {
            throw new IllegalArgumentException("maxConnections must be positive");
        }
        if (builder.asyncQueueCapacity < 1) {
            throw new IllegalArgumentException("asyncQueueCapacity must be positive");
        }
        this.url = builder.url;
        this.user = builder.user;
        this.credentialChars = builder.credentialChars.clone();
        this.connectTimeoutSeconds = builder.connectTimeoutSeconds;
        this.queryTimeoutSeconds = builder.queryTimeoutSeconds;
        this.driverProperties = new Properties();
        this.driverProperties.putAll(builder.driverProperties);
        this.writeOptions = builder.writeOptions;
        validateRootSchema(builder.rootSchema);
        // JDBC resolves search paths (including quoted identifiers and missing schemas).
        boolean hasPath = driverProperties.containsKey("currentSchema")
                || SEARCH_PATH_OPTION.matcher(driverProperties.getProperty("options", "")).find();
        this.rootSchema = builder.rootSchema == null && !hasPath ? "milvus" : builder.rootSchema;
        this.maxConnections = builder.maxConnections;
        this.asyncQueueCapacity = builder.asyncQueueCapacity;
    }

    private static void validateRootSchema(String value) {
        if (value == null) {
            return;
        }
        if (value.isEmpty() || value.indexOf('\0') >= 0
                || !StandardCharsets.UTF_8.newEncoder().canEncode(value)
                || value.getBytes(StandardCharsets.UTF_8).length > 63) {
            throw new IllegalArgumentException(
                    "Root schema must be a valid SQL identifier of 1..63 UTF-8 bytes");
        }
        int offset = 0;
        while (offset < value.length()) {
            int codePoint = value.codePointAt(offset);
            boolean isValid = offset == 0
                    ? Character.isLetter(codePoint) || codePoint == '_'
                    : Character.isLetterOrDigit(codePoint) || codePoint == '_' || codePoint == '$';
            if (!isValid) {
                throw new IllegalArgumentException(
                        "Root schema must be a valid SQL identifier of 1..63 UTF-8 bytes");
            }
            offset += Character.charCount(codePoint);
        }
    }

    private static void validateUrl(String value) {
        if (value == null || !value.startsWith("jdbc:opengauss://")) {
            throw new IllegalArgumentException("Use a JDBC openGauss URL");
        }
        try {
            URI uri = URI.create(value.substring(5));
            if (uri.getHost() == null
                    || uri.getUserInfo() != null
                    || uri.getQuery() != null
                    || uri.getFragment() != null
                    || uri.getPath() == null
                    || uri.getPath().length() < 2) {
                throw new IllegalArgumentException("Invalid JDBC URL");
            }
        } catch (IllegalArgumentException failure) {
            throw new IllegalArgumentException(
                    "JDBC URL must contain host and physical database; pass options separately");
        }
    }

    /**
     * Creates a JDBC settings builder.
     *
     * @return a new connection settings builder
     */
    public static Builder builder() {
        return new Builder();
    }

    /**
     * Returns the validated JDBC physical database URL.
     *
     * @return the validated JDBC physical database URL
     */
    public String getUrl() {
        return url;
    }

    /**
     * Returns the per-statement timeout in seconds.
     *
     * @return the per-statement timeout in seconds
     */
    public int getQueryTimeoutSeconds() {
        return queryTimeoutSeconds;
    }

    int getConnectTimeoutSeconds() {
        return connectTimeoutSeconds;
    }

    /**
     * Returns the immutable SDK batch transfer and storage settings.
     *
     * @return batch transfer and storage settings
     */
    public WriteOptions getWriteOptions() {
        return writeOptions;
    }

    /**
     * Returns the explicit root, null for a driver search path, or milvus by default.
     *
     * @return the configured root schema name or null when omitted
     */
    public String getRootSchema() {
        return rootSchema;
    }

    /**
     * Returns the maximum number of main pool connections owned by one client instance.
     *
     * @return the positive main connection pool limit
     */
    public int getMaxConnections() {
        return maxConnections;
    }

    /**
     * Returns the bounded waiting queue capacity for asynchronous read operations.
     *
     * @return the positive asynchronous read queue capacity
     */
    public int getAsyncQueueCapacity() {
        return asyncQueueCapacity;
    }

    Properties trackingProperties() {
        Properties tracking = new Properties();
        for (String key : new String[] {"targetServerType", "forceTargetServerSlave"}) {
            String value = driverProperties.getProperty(key);
            if (value != null) {
                tracking.setProperty(key, value);
            }
        }
        return tracking;
    }

    Properties connectionProperties() {
        Properties result = new Properties();
        result.putAll(driverProperties);
        if (user != null) {
            result.setProperty("user", user);
        }
        result.setProperty("password", new String(credentialChars));
        result.setProperty("connectTimeout", Integer.toString(connectTimeoutSeconds));
        result.setProperty("socketTimeout", Integer.toString(queryTimeoutSeconds));
        result.setProperty("ApplicationName", "opengauss_milvus_sdk");
        return result;
    }

    /**
     * Executes the toString operation.
     *
     * @return timeout settings without credentials or connection addresses
     */
    public String toString() {
        return "JdbcConnectionConfig{connectTimeoutSeconds="
                + connectTimeoutSeconds
                + ", queryTimeoutSeconds="
                + queryTimeoutSeconds
                + ", maxConnections="
                + maxConnections
                + ", asyncQueueCapacity="
                + asyncQueueCapacity
                + ", connectionDetails=<redacted>}";
    }

    /**
     * Builds or consumes the connection boundary contract.
     *
     * @since 0.1.0
     */
    public static final class Builder {
        private String url;
        private String user;
        private char[] credentialChars = new char[0];
        private int connectTimeoutSeconds = 10;
        private int queryTimeoutSeconds = 30;
        private final Properties driverProperties = new Properties();
        private WriteOptions writeOptions = WriteOptions.DEFAULT;
        private String rootSchema;
        private int maxConnections = DEFAULT_MAX_CONNECTIONS;
        private int asyncQueueCapacity = DEFAULT_ASYNC_QUEUE_CAPACITY;

        /**
         * Sets the JDBC physical database URL.
         *
         * @param value the value to validate or convert
         * @return this builder
         */
        public Builder url(String value) {
            url = value;
            return this;
        }

        /**
         * Sets the database account.
         *
         * @param value the value to validate or convert
         * @return this builder
         */
        public Builder user(String value) {
            user = value;
            return this;
        }

        /**
         * Copies the authentication characters.
         *
         * @param value the value to validate or convert
         * @return this builder with a defensive credential copy
         */
        public Builder password(char[] value) {
            Arrays.fill(credentialChars, '\0');
            credentialChars = value == null ? new char[0] : value.clone();
            return this;
        }

        /**
         * Sets the driver connection timeout in seconds.
         *
         * @param value the value to validate or convert
         * @return this builder
         */
        public Builder connectTimeoutSeconds(int value) {
            connectTimeoutSeconds = value;
            return this;
        }

        /**
         * Sets the per-statement and driver socket timeout in seconds.
         *
         * @param value the value to validate or convert
         * @return this builder
         */
        public Builder queryTimeoutSeconds(int value) {
            queryTimeoutSeconds = value;
            return this;
        }

        /**
         * Sets a non-credential driver option.
         *
         * @param name the logical resource name or configuration key
         * @param value the value to validate or convert
         * @return this builder
         */
        public Builder driverProperty(String name, String value) {
            String key = name == null ? "" : name.toLowerCase(Locale.ROOT);
            if (key.isEmpty()
                    || key.contains("password")
                    || key.equals("user")
                    || key.equals("connecttimeout")
                    || key.equals("sockettimeout")) {
                throw new IllegalArgumentException(
                        "Use the dedicated credential and timeout settings");
            }
            boolean isUnsupported = key.equals("socketfactory")
                    || (key.equals("sslfactory") && !"org.opengauss.ssl.LibPQFactory".equals(value)
                            && !"org.opengauss.ssl.jdbc4.LibPQFactory".equals(value));
            isUnsupported |= (key.equals("sslhostnameverifier")
                            && !"org.opengauss.ssl.PGjdbcHostnameVerifier".equals(value));
            isUnsupported |= key.equals("enable_ce") && "1".equals(value);
            isUnsupported |= ((key.equals("enable_ce") || key.equals("enableatf")
                            || key.equals("enablestatementloadbalance")) && Boolean.parseBoolean(value));
            if (isUnsupported || (key.equals("atflevel") && "U".equalsIgnoreCase(value))
                    || (key.equals("autobalance") && "leastconn".equalsIgnoreCase(value))) {
                throw new IllegalArgumentException(
                        "Custom transport, replay and multi-connection options are unsupported");
            }
            driverProperties.setProperty(name, value);
            return this;
        }

        /**
         * Configures batch transfer and fillfactor for new collection tables.
         *
         * @param options the batch transfer and storage settings
         * @return this builder
         * @throws NullPointerException if options are missing
         */
        public Builder writeOptions(WriteOptions options) {
            this.writeOptions = java.util.Objects.requireNonNull(options, "Write options are required");
            return this;
        }

        /**
         * Configures an explicit SQL schema for the default logical database and namespace registry.
         *
         * @param value schema identifier (1..63 UTF-8 bytes), or null to use currentSchema or milvus
         * @return this builder
         */
        public Builder rootSchema(String value) {
            this.rootSchema = value;
            return this;
        }

        /**
         * Sets the maximum number of main pool JDBC connections for this client.
         *
         * @param value positive connection limit (1 enables serialized main pool mode, default 16)
         * @return this builder
         */
        public Builder maxConnections(int value) {
            this.maxConnections = value;
            return this;
        }

        /**
         * Sets the bounded waiting queue capacity for asynchronous read requests.
         *
         * @param value positive waiting queue capacity (default 32)
         * @return this builder
         */
        public Builder asyncQueueCapacity(int value) {
            this.asyncQueueCapacity = value;
            return this;
        }

        /**
         * Builds a defensive copy of these JDBC settings.
         *
         * @return an immutable defensive copy of the settings
         */
        public JdbcConnectionConfig build() {
            return new JdbcConnectionConfig(this);
        }
    }
}
