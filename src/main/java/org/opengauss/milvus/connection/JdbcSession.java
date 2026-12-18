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

import io.milvus.exception.MilvusException;
import io.milvus.v2.exception.ErrorCode;
import io.milvus.v2.exception.MilvusClientException;
import org.opengauss.GlobalConnectionTracker;
import org.opengauss.core.BaseConnection;
import org.opengauss.core.QueryExecutor;
import org.opengauss.milvus.JdbcConnectionConfig;
import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.iterator.IteratorRegistry.Registration;
import org.opengauss.milvus.schema.Checks;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.SQLException;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Deque;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.Properties;
import java.util.Set;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CompletionException;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Supplier;

/**
 * Pooled JDBC session managing 1..N main connections, independent secondary connections,
 * entry-frozen operation contexts, bounded close draining, and no automatic request replay.
 *
 * @since 0.1.0
 */
public final class JdbcSession implements AutoCloseable {
    private static final Logger LOGGER = LoggerFactory.getLogger(JdbcSession.class);
    private static final int MAX_ACTIVE_UTILITIES = 8;
    private static final long WAIT_POLL_NANOS = TimeUnit.MILLISECONDS.toNanos(25L);
    private static final long OPENER_IDLE_SECONDS = 10L;
    private static final long POST_ABORT_SETTLE_NANOS = TimeUnit.MILLISECONDS.toNanos(100L);

    private final ConnectionSource connectionSource;
    private final int timeoutSeconds;
    private final int maxConnections;
    private final int openerLimit;
    private final ThreadPoolExecutor openerExecutor;
    private final Object poolMonitor = new Object();
    private final Object openerMonitor = new Object();
    private final Deque<BaseConnection> idle = new ArrayDeque<>();
    private final Set<MainLease> inFlight = new LinkedHashSet<>();
    private final Set<ConnectionAttempt<?>> activeAttempts = new LinkedHashSet<>();
    private int creating;
    private OpenGaussMilvusException releaseFailure;
    private final Properties trackingProperties;
    private volatile State state = State.OPEN;
    private volatile boolean isAdmissionStopped;
    private volatile boolean isUtilityInvalid;
    private volatile String serverVersion;
    private final String configuredRootSchema;
    private final String schema;
    private final String physicalDatabase;
    private volatile NamespaceResolver namespaceResolver;
    private final ThreadLocal<OperationContext> currentOperation = new ThreadLocal<>();
    private final Set<UtilityLease> activeUtilities = new LinkedHashSet<>();

    /**
     * Creates a pooled recoverable session using the default main connection pool limit.
     *
     * @param source internal native connection factory
     * @param timeoutSeconds positive request timeout
     * @param startupSeconds positive startup timeout
     * @param tracking non-credential tracker settings
     */
    public JdbcSession(ConnectionSource source, int timeoutSeconds, int startupSeconds, Properties tracking) {
        this(source, timeoutSeconds, startupSeconds, tracking, null, JdbcConnectionConfig.DEFAULT_MAX_CONNECTIONS);
    }

    /**
     * Creates a pooled recoverable session with an optional explicit root SQL schema.
     *
     * @param source internal native connection factory
     * @param timeoutSeconds positive request timeout
     * @param startupSeconds positive startup timeout
     * @param tracking non-credential tracker settings
     * @param rootSchema optional explicit root SQL schema, or null to use current_schema()
     */
    public JdbcSession(ConnectionSource source, int timeoutSeconds, int startupSeconds,
            Properties tracking, String rootSchema) {
        this(source, timeoutSeconds, startupSeconds, tracking, rootSchema,
                JdbcConnectionConfig.DEFAULT_MAX_CONNECTIONS);
    }

    /**
     * Creates a pooled recoverable session with explicit root schema and main pool capacity.
     *
     * @param source internal native connection factory
     * @param timeoutSeconds positive request timeout
     * @param startupSeconds positive startup timeout
     * @param tracking non-credential tracker settings
     * @param rootSchema optional explicit root SQL schema, or null to use current_schema()
     * @param maxConnections positive maximum number of main pool connections
     */
    public JdbcSession(ConnectionSource source, int timeoutSeconds, int startupSeconds,
            Properties tracking, String rootSchema, int maxConnections) {
        if (maxConnections < 1) {
            throw new IllegalArgumentException("maxConnections must be positive");
        }
        this.connectionSource = source;
        this.timeoutSeconds = timeoutSeconds;
        this.maxConnections = maxConnections;
        this.openerLimit = maxConnections == 1 ? 1 : maxConnections + MAX_ACTIVE_UTILITIES;
        this.trackingProperties = new Properties();
        this.trackingProperties.putAll(tracking);
        this.configuredRootSchema = rootSchema;
        this.openerExecutor = newOpenerExecutor(openerLimit);
        ConnectionClaim<ConnectionInfo> initial;
        boolean isInitialized = false;
        try {
            initial = acquireInitialConnection(source, deadlineAfter(startupSeconds));
            isInitialized = true;
        } finally {
            if (!isInitialized) {
                openerExecutor.shutdown();
            }
        }
        this.serverVersion = initial.value.version;
        this.schema = initial.value.schema;
        this.physicalDatabase = initial.value.database;
        synchronized (poolMonitor) {
            idle.addFirst(initial.connection);
        }
    }

    private JdbcSession(ConnectionClaim<ConnectionInfo> claim, JdbcSession owner) {
        this.timeoutSeconds = owner.timeoutSeconds;
        this.maxConnections = 1;
        this.openerLimit = 0;
        this.trackingProperties = owner.trackingProperties;
        this.configuredRootSchema = owner.configuredRootSchema;
        this.connectionSource = null;
        this.openerExecutor = null;
        this.serverVersion = claim.value.version;
        this.schema = claim.value.schema;
        this.physicalDatabase = claim.value.database;
        synchronized (poolMonitor) {
            idle.addFirst(claim.connection);
        }
    }

    static final class MainLease {
        private final BaseConnection connection;
        private final SqlContext sql;
        private final AtomicBoolean released = new AtomicBoolean(false);
        private volatile boolean isInvalid;

        MainLease(BaseConnection connection, SqlContext sql) {
            this.connection = connection;
            this.sql = sql;
        }

        BaseConnection connection() {
            return connection;
        }

        SqlContext sql() {
            return sql;
        }

        void markInvalid() {
            isInvalid = true;
        }

        boolean isInvalid() {
            return isInvalid;
        }

        boolean isReleased() {
            return released.get();
        }

        void releaseOnce(Properties tracking) throws SQLException {
            if (released.compareAndSet(false, true)) {
                releaseNative(connection, tracking);
            }
        }

        void forceAbort(Properties tracking) throws SQLException {
            markInvalid();
            releaseOnce(tracking);
        }
    }

    /**
     * Supplies a connection for the remaining acquisition deadline.
     *
     * @since 0.1.0
     */
    @FunctionalInterface
    public interface ConnectionSource {
        /**
         * Opens a fresh JDBC connection.
         *
         * @param deadline absolute nanoTime deadline for acquisition and initialization
         * @return the connection transferred to the session's acquisition task
         */
        BaseConnection open(long deadline);
    }

    /**
     * Owns one call-scoped short-lived ANALYZE session independent of the main connection pool.
     *
     * @since 0.1.0
     */
    public static final class UtilityLease implements AutoCloseable {
        private JdbcSession session;
        private JdbcSession owner;

        /**
         * Opens the separate utility lease, using the active operation deadline.
         *
         * @param source the routed client session that owns the JDBC connection settings
         */
        public void open(JdbcSession source) {
            synchronized (this) {
                if (session != null || owner != null) {
                    throw new IllegalStateException("Utility lease is already open");
                }
            }
            source.reserveUtility(this);
            boolean isRegistered = false;
            JdbcSession created = null;
            try {
                ConnectionClaim<ConnectionInfo> claim = source.openSecondary(
                        (candidate, deadline) -> source.initializeAndCommit(candidate, deadline, false));
                created = new JdbcSession(claim, source);
                synchronized (this) {
                    if (source.confirmUtilityOpen(this)) {
                        owner = source;
                        session = created;
                        isRegistered = true;
                    }
                }
                if (!isRegistered) {
                    closeRejectedUtility(created);
                    throw OpenGaussMilvusException.closed();
                }
            } finally {
                if (!isRegistered) {
                    source.unregisterUtility(this);
                    if (created != null && session != created) {
                        closeQuietly(created);
                    }
                }
            }
        }

        private static void closeRejectedUtility(JdbcSession created) {
            try {
                created.close();
            } catch (OpenGaussMilvusException cleanup) {
                OpenGaussMilvusException closed = OpenGaussMilvusException.closed();
                closed.addSuppressed(cleanup);
                throw closed;
            }
        }

        private static void closeQuietly(JdbcSession created) {
            try {
                created.close();
            } catch (OpenGaussMilvusException | IllegalStateException ignored) {
                // Cleanup after an already-propagating exception.
            }
        }

        /**
         * Executes a trusted utility statement using the main request's remaining time.
         *
         * @param command the top-level utility SQL
         * @param timeoutMillis the remaining execution budget
         */
        public void execute(String command, int timeoutMillis) {
            JdbcSession active;
            synchronized (this) {
                active = session;
            }
            if (active == null) {
                throw OpenGaussMilvusException.closed();
            }
            try {
                active.runTopLevel(ignored -> command, timeoutMillis);
            } catch (OpenGaussMilvusException failure) {
                if ("unknown".equals(failure.getCommitOutcome())) {
                    try {
                        close();
                    } catch (OpenGaussMilvusException cleanup) {
                        failure.addSuppressed(JdbcDiagnostics.failure(
                                "ANALYZE connection cleanup failed", cleanup, "unknown",
                                OpenGaussMilvusException.STAGE_ANALYZE));
                    }
                }
                throw failure;
            }
        }

        /**
         * Physically terminates the utility connection.
         */
        @Override
        public void close() {
            JdbcSession borrowed;
            JdbcSession parent;
            synchronized (this) {
                borrowed = session;
                parent = owner;
                session = null;
                owner = null;
            }
            if (parent != null) {
                parent.unregisterUtility(this);
            }
            if (borrowed != null) {
                borrowed.close();
            }
        }
    }

    private static ThreadPoolExecutor newOpenerExecutor(int concurrency) {
        ThreadPoolExecutor executor = new ThreadPoolExecutor(
                concurrency,
                concurrency,
                OPENER_IDLE_SECONDS,
                TimeUnit.SECONDS,
                new ArrayBlockingQueue<>(concurrency),
                action -> {
                    Thread worker = new Thread(action, "opengauss-milvus-reconnect");
                    worker.setDaemon(true);
                    worker.setUncaughtExceptionHandler((thread, failure) ->
                            LOGGER.warn(thread.getName() + " terminated unexpectedly"));
                    return worker;
                });
        executor.allowCoreThreadTimeOut(true);
        return executor;
    }

    private ConnectionInfo initialize(Connection candidate, SqlContext sql) throws SQLException {
        if (timeoutSeconds < 1 || !candidate.getAutoCommit()) {
            throw new SQLException(
                    "A fresh auto-commit connection and positive timeout are required", "25001");
        }
        candidate.setAutoCommit(false);
        String namespace = resolveInitialSchema(candidate, sql);
        String version = candidate.getMetaData().getDatabaseProductVersion();
        return new ConnectionInfo(version, namespace, candidate.getCatalog());
    }

    private String resolveInitialSchema(Connection candidate, SqlContext sql) throws SQLException {
        if (configuredRootSchema != null) {
            String product = candidate.getMetaData().getDatabaseProductName();
            if ("openGauss".equalsIgnoreCase(product) || "PostgreSQL".equalsIgnoreCase(product)) {
                boolean hasSchema = sql.query(
                        "SELECT EXISTS(SELECT 1 FROM pg_catalog.pg_namespace WHERE nspname=?)",
                        rows -> rows.next() && rows.getBoolean(1),
                        Collections.singletonList(configuredRootSchema));
                if (!hasSchema) {
                    throw new SQLException("Configured root schema does not exist", "3F000");
                }
            }
            return configuredRootSchema;
        }
        String namespace = sql.query("SELECT current_schema()", rows -> {
            rows.next();
            return rows.getString(1);
        });
        if (namespace == null || namespace.isEmpty()) {
            throw new SQLException("A current JDBC schema is required", "3F000");
        }
        return namespace;
    }

    /**
     * Enables empty string storage only for openGauss A-mode sessions.
     *
     * @param connection the initialized physical connection
     * @param sql its transaction executor
     * @throws SQLException if product detection or compatibility configuration fails
     */
    static void configureEmptyStrings(Connection connection, SqlContext sql) throws SQLException {
        if (!"openGauss".equalsIgnoreCase(connection.getMetaData().getDatabaseProductName())) {
            return;
        }
        String compatibility = sql.query("SHOW sql_compatibility", rows -> {
            rows.next();
            return rows.getString(1);
        });
        sql.checkDeadline();
        if (!"A".equalsIgnoreCase(compatibility)) {
            return;
        }
        String options = sql.query("SHOW behavior_compat_options", rows -> {
            rows.next();
            return rows.getString(1);
        });
        sql.checkDeadline();
        if (Arrays.stream(options.split(","))
                .anyMatch(option -> "accept_empty_str".equalsIgnoreCase(option.trim()))) {
            return;
        }
        String updated = options.trim().isEmpty() ? "accept_empty_str" : options + ",accept_empty_str";
        sql.query("SELECT pg_catalog.set_config('behavior_compat_options', ?, false)",
                rows -> Boolean.TRUE, Collections.singletonList(updated));
        sql.checkDeadline();
    }

    private static final class ConnectionInfo {
        private final String version;
        private final String schema;
        private final String database;

        private ConnectionInfo(String version, String schema, String database) {
            this.version = version;
            this.schema = schema;
            this.database = database;
        }
    }

    /**
     * Resolves an operation's logical database while its transaction is active.
     *
     * @since 0.1.0
     */
    @FunctionalInterface
    public interface NamespaceResolver {
        /**
         * Validates and resolves the selected logical namespace in the current transaction.
         *
         * @param sql the owned SQL executor
         * @param database the requested logical database, or null for the selected default
         * @return the validated physical schema
         * @throws SQLException if namespace lookup fails
         */
        String resolve(SqlContext sql, String database) throws SQLException;
    }

    /**
     * Installs the client's namespace resolver before public operations begin.
     *
     * @param resolver the immutable namespace resolution strategy
     */
    public void configureNamespaceResolver(NamespaceResolver resolver) {
        synchronized (poolMonitor) {
            if (namespaceResolver != null || currentOperation.get() != null) {
                throw new IllegalStateException("Namespace resolution is already configured");
            }
            namespaceResolver = Objects.requireNonNull(resolver, "Namespace resolver is required");
        }
    }

    /**
     * Returns the operation context bound to the current thread, or null outside an operation.
     *
     * @return the active operation context or null
     */
    public OperationContext currentOperation() {
        return currentOperation.get();
    }

    /**
     * Operation executed inside a routed context that may block interruptibly.
     *
     * @param <T> the result type
     * @since 0.1.0
     */
    @FunctionalInterface
    public interface InterruptibleOperation<T> {
        /**
         * Executes the routed operation.
         *
         * @return the operation result
         * @throws InterruptedException if interrupted while waiting for admission
         */
        T run() throws InterruptedException;
    }

    /**
     * Freezes request routing in a fresh {@link OperationContext} across the entire public operation.
     *
     * @param database the frozen effective logical database or null for direct session tests
     * @param operation the public operation executed with the frozen context
     * @param <T> the public result type
     * @return the operation result
     */
    public <T> T route(String database, Supplier<T> operation) {
        OperationContext context = beginRoutedContext(database, newDeadline());
        try {
            return operation.get();
        } finally {
            endRoutedContext(context);
        }
    }

    /**
     * Lets a database switch waiting for a pool lease be interrupted before route changes.
     *
     * @param database the candidate logical database
     * @param operation the switch after route entry
     * @param <T> the result type
     * @return the switch result
     * @throws InterruptedException if interrupted before entering or while waiting for admission
     */
    public <T> T routeInterruptibly(String database, Supplier<T> operation)
            throws InterruptedException {
        return executeRoutedInterruptibly(database, operation::get);
    }

    /**
     * Runs an interruptible operation inside a frozen routed {@link OperationContext}.
     *
     * @param database the candidate logical database
     * @param operation the interruptible routed work
     * @param <T> the result type
     * @return the operation result
     * @throws InterruptedException if interrupted before entering or while waiting for admission
     */
    public <T> T executeRoutedInterruptibly(String database, InterruptibleOperation<T> operation)
            throws InterruptedException {
        if (Thread.interrupted()) {
            throw new InterruptedException("Interrupted while waiting for JDBC session admission");
        }
        OperationContext context = beginRoutedContext(database, newDeadline());
        try {
            return operation.run();
        } finally {
            endRoutedContext(context);
        }
    }

    private OperationContext beginRoutedContext(String database, long deadline) {
        if (currentOperation.get() != null) {
            throw new OpenGaussMilvusException(
                    ErrorCode.CLIENT_ERROR,
                    "Nested logical database routing is not supported",
                    null,
                    "not_started");
        }
        if (isClosed()) {
            throw OpenGaussMilvusException.closed();
        }
        OperationContext context = OperationContext.routed(database, deadline);
        currentOperation.set(context);
        return context;
    }

    private void endRoutedContext(OperationContext expected) {
        if (currentOperation.get() == expected) {
            currentOperation.remove();
        }
    }

    /**
     * Opens and initializes a separately owned cursor independent of the main connection pool.
     *
     * @param registration receives the fully initialized cursor before declaration
     * @return a fresh initialized cursor lease
     */
    public CursorLease openCursor(Registration registration) {
        ConnectionClaim<SqlContext> claim = openSecondary((candidate, deadline) -> {
            SqlContext sql = new SqlContext(candidate, timeoutSeconds);
            CursorLease.initialize(candidate, sql, timeoutSeconds, deadline);
            return sql;
        });
        CursorLease lease = new CursorLease(claim.connection, claim.value, trackingProperties);
        registration.retain(lease);
        return lease;
    }

    private <T> ConnectionClaim<T> openSecondary(InitializeConnection<T> initialize) {
        OperationContext active = currentOperation.get();
        if (active == null || !active.isRouted() || connectionSource == null) {
            throw new IllegalStateException("A routed JDBC request is required for a second connection");
        }
        ConnectionAttempt<T> attempt = new ConnectionAttempt<>(
                connectionSource, active.deadlineNanos(), initialize, "Secondary JDBC connection failed");
        try {
            return runConnectionAttempt(attempt, false);
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw connectWaitInterrupted();
        }
    }

    private ConnectionClaim<ConnectionInfo> acquireInitialConnection(ConnectionSource source, long deadline) {
        ConnectionAttempt<ConnectionInfo> attempt = new ConnectionAttempt<>(
                source,
                deadline,
                (candidate, budget) -> initializeAndCommit(candidate, budget, false),
                "JDBC initialization failed");
        try {
            return runConnectionAttempt(attempt, false);
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw connectWaitInterrupted();
        }
    }

    private ConnectionClaim<ConnectionInfo> acquirePooledConnection(long deadline, boolean isInterruptible)
            throws InterruptedException {
        ConnectionAttempt<ConnectionInfo> attempt = new ConnectionAttempt<>(
                connectionSource,
                deadline,
                (candidate, budget) -> initializeAndCommit(candidate, budget, true),
                "JDBC connection recovery failed");
        return runConnectionAttempt(attempt, isInterruptible);
    }

    private <T> ConnectionClaim<T> runConnectionAttempt(ConnectionAttempt<T> attempt, boolean isInterruptible)
            throws InterruptedException {
        submitConnectionAttempt(attempt, isInterruptible);
        try {
            return attempt.await(isInterruptible);
        } finally {
            attempt.abandon();
            synchronized (openerMonitor) {
                openerMonitor.notifyAll();
            }
        }
    }

    private <T> void submitConnectionAttempt(ConnectionAttempt<T> attempt, boolean isInterruptible)
            throws InterruptedException {
        synchronized (openerMonitor) {
            while (true) {
                if (isAdmissionStopped || state != State.OPEN) {
                    throw OpenGaussMilvusException.closed();
                }
                if (isInterruptible && Thread.interrupted()) {
                    throw new InterruptedException("Connection wait interrupted");
                }
                if (activeAttempts.size() < openerLimit) {
                    activeAttempts.add(attempt);
                    try {
                        openerExecutor.execute(attempt);
                    } catch (RejectedExecutionException rejected) {
                        activeAttempts.remove(attempt);
                        throw OpenGaussMilvusException.closed();
                    }
                    return;
                }
                if (countAbandonedAttempts() >= openerLimit) {
                    throw OpenGaussMilvusException.builder(
                                    ErrorCode.SERVER_ERROR, "Previous JDBC connection attempt is still ending")
                            .sqlState("08001")
                            .commitOutcome("not_started")
                            .stage(OpenGaussMilvusException.STAGE_CONNECT)
                            .diagnostic("openGauss connection failed (SQLSTATE 08001)")
                            .build();
                }
                waitForOpenerSlot(attempt.deadline, isInterruptible);
            }
        }
    }

    private void waitForOpenerSlot(long deadline, boolean isInterruptible) throws InterruptedException {
        long remaining = remainingNanos(deadline, OpenGaussMilvusException.STAGE_CONNECT);
        try {
            TimeUnit.NANOSECONDS.timedWait(openerMonitor, Math.min(remaining, WAIT_POLL_NANOS));
        } catch (InterruptedException interrupted) {
            if (isInterruptible) {
                throw interrupted;
            }
            Thread.currentThread().interrupt();
            throw connectWaitInterrupted();
        }
    }

    private static OpenGaussMilvusException connectWaitInterrupted() {
        return OpenGaussMilvusException.builder(
                        ErrorCode.CLIENT_ERROR, "Interrupted while waiting for a JDBC connection")
                .sqlState("HY008")
                .commitOutcome("not_started")
                .stage(OpenGaussMilvusException.STAGE_CONNECT)
                .diagnostic("openGauss connection canceled (SQLSTATE HY008)")
                .build();
    }

    private int countAbandonedAttempts() {
        int abandoned = 0;
        for (ConnectionAttempt<?> attempt : activeAttempts) {
            if (attempt.isAbandoned()) {
                abandoned++;
            }
        }
        return abandoned;
    }

    private long newDeadline() {
        return deadlineAfter(timeoutSeconds);
    }

    private static long deadlineAfter(int seconds) {
        return System.nanoTime() + TimeUnit.SECONDS.toNanos(seconds);
    }

    private static OpenGaussMilvusException admissionTimeout(String stage) {
        String diagnostic = OpenGaussMilvusException.STAGE_CONNECT.equals(stage)
                ? "openGauss connection timed out (SQLSTATE HYT00)"
                : "openGauss execution timed out (SQLSTATE HYT00)";
        return OpenGaussMilvusException.builder(
                        ErrorCode.CLIENT_ERROR, "JDBC request deadline expired before execution")
                .sqlState("HYT00")
                .commitOutcome("not_started")
                .stage(stage)
                .timedOut(true)
                .diagnostic(diagnostic)
                .build();
    }

    private void reserveUtility(UtilityLease utility) {
        synchronized (activeUtilities) {
            if (isAdmissionStopped || state != State.OPEN) {
                throw OpenGaussMilvusException.closed();
            }
            Checks.require(activeUtilities.size() < MAX_ACTIVE_UTILITIES,
                    "At most " + MAX_ACTIVE_UTILITIES + " active utility sessions are supported");
            activeUtilities.add(utility);
        }
    }

    private boolean confirmUtilityOpen(UtilityLease utility) {
        synchronized (activeUtilities) {
            return !isAdmissionStopped && state == State.OPEN && activeUtilities.contains(utility);
        }
    }

    private void unregisterUtility(UtilityLease utility) {
        synchronized (activeUtilities) {
            activeUtilities.remove(utility);
        }
    }

    private enum State {
        OPEN,
        CLOSED
    }

    /**
     * Transaction work executed once on a borrowed main connection lease.
     *
     * @param <T> the result type
     * @since 0.1.0
     */
    @FunctionalInterface
    public interface Work<T> {
        /**
         * Performs SQL work within the owning transaction.
         *
         * @param sql the bound SQL executor for the current transaction
         * @return the result of the single committed transaction
         * @throws SQLException if the underlying operation cannot complete
         */
        T run(SqlContext sql) throws SQLException;
    }

    /**
     * Runs one transaction without retrying it.
     *
     * @param work the transaction work executed once
     * @param <T> the result type
     * @return the result of the single committed transaction
     */
    public <T> T run(Work<T> work) {
        return run(work, false);
    }

    /**
     * Runs one transaction without retrying it, allowing interruption while waiting for admission.
     *
     * @param work the transaction work executed once
     * @param <T> the result type
     * @return the result of the single committed transaction
     * @throws InterruptedException if interrupted while waiting for a main connection lease
     */
    public <T> T runInterruptibly(Work<T> work) throws InterruptedException {
        return runInternal(work, false, true);
    }

    /**
     * Runs one request with a shared execution budget and bounded driver cancellation.
     *
     * @param work the complete request, invoked once
     * @param <T> the request result type
     * @return the result after a known commit
     */
    public <T> T runBounded(Work<T> work) {
        return run(work, true);
    }

    /**
     * Resolves a trusted SQL utility statement in a transaction and executes it once in
     * autocommit on the same leased connection.
     *
     * @param prepare the transactional resolution of a standalone SQL statement
     */
    public void runTopLevel(Work<String> prepare) {
        runTopLevel(prepare, 0);
    }

    /**
     * Executes utility SQL with an optional tighter proven driver timeout, in milliseconds.
     *
     * @param prepare resolves the utility command within a transaction
     * @param timeoutMillis the tighter timeout, or zero to use the session timeout
     */
    public void runTopLevel(Work<String> prepare, int timeoutMillis) {
        OperationContext existing = currentOperation.get();
        boolean isContextOwner = existing == null;
        OperationContext active = isContextOwner ? OperationContext.unrouted(newDeadline()) : existing;
        if (isContextOwner) {
            currentOperation.set(active);
        }
        try {
            if (active.isInTransaction()) {
                throw new OpenGaussMilvusException(
                        ErrorCode.CLIENT_ERROR,
                        "Top-level utility SQL cannot run inside an active transaction",
                        null,
                        "not_started");
            }
            boolean isLeaseOwner = false;
            MainLease lease = active.mainLease();
            if (lease == null) {
                lease = borrowMainLeaseUninterruptibly(active);
                isLeaseOwner = true;
            }
            runTopLevelOnLease(active, lease, prepare, timeoutMillis, isLeaseOwner);
        } finally {
            if (isContextOwner) {
                currentOperation.remove();
            }
        }
    }

    private void runTopLevelOnLease(
            OperationContext active, MainLease lease, Work<String> prepare,
            int timeoutMillis, boolean isLeaseOwner) {
        RuntimeException failure = null;
        boolean isCompleted = false;
        try {
            String command = transact(active, lease, prepare, false);
            active.enterTransaction();
            try {
                executeTopLevel(active, lease, command, timeoutMillis);
            } finally {
                active.exitTransaction();
            }
            isCompleted = true;
        } catch (MilvusClientException | MilvusException | IllegalArgumentException
                | IllegalStateException | UnsupportedOperationException | NullPointerException
                | ArithmeticException | IndexOutOfBoundsException | ClassCastException
                | SecurityException | RejectedExecutionException | CompletionException problem) {
            failure = problem;
            throw problem;
        } finally {
            if (isLeaseOwner) {
                releaseMainLease(active, failure, isCompleted);
            }
        }
    }

    private void executeTopLevel(OperationContext active, MainLease lease, String command, int timeoutMillis) {
        boolean hasStarted = false;
        boolean hasExecuted = false;
        boolean isCompleted = false;
        try {
            TransactionModeRestore restore = () -> setAutoCommitMode(lease, false);
            setAutoCommitMode(lease, true);
            try (TransactionModeRestore ignored = restore;
                    PreparedStatement statement = lease.sql().prepare(command, Collections.emptyList())) {
                if (timeoutMillis > 0) {
                    statement.unwrap(org.opengauss.jdbc.PgStatement.class).setQueryTimeoutMs(timeoutMillis);
                }
                hasStarted = true;
                statement.executeUpdate();
                hasExecuted = true;
            }
            active.setLastTransactionUnknown(false);
            isCompleted = true;
        } catch (SQLException | RuntimeException problem) {
            isCompleted = true;
            String sqlState = problem instanceof SQLException ? ((SQLException) problem).getSQLState() : null;
            if (hasExecuted || (hasStarted && (sqlState == null || sqlState.startsWith("08")))) {
                markLeaseInvalid(lease);
            }
            String outcome = hasExecuted ? "committed"
                    : hasStarted ? (!lease.isInvalid() ? "rolled_back" : "unknown") : "not_started";
            if ("unknown".equals(outcome)) {
                active.setLastTransactionUnknown(true);
            }
            OpenGaussMilvusException diagnostic =
                    JdbcDiagnostics.failure("JDBC utility statement failed", problem, outcome,
                            OpenGaussMilvusException.STAGE_ANALYZE);
            for (Throwable cleanup : problem.getSuppressed()) {
                diagnostic.addSuppressed(JdbcDiagnostics.failure(
                        "JDBC utility statement cleanup failed", cleanup, "unknown",
                        OpenGaussMilvusException.STAGE_ANALYZE));
            }
            throw diagnostic;
        } finally {
            if (!isCompleted) {
                markLeaseInvalid(lease);
                if (hasStarted && !hasExecuted) {
                    active.setLastTransactionUnknown(true);
                }
            }
        }
    }

    private void setAutoCommitMode(MainLease lease, boolean isEnabled) throws SQLException {
        boolean isSucceeded = false;
        try {
            lease.connection().setAutoCommit(isEnabled);
            isSucceeded = true;
        } finally {
            if (!isSucceeded) {
                markLeaseInvalid(lease);
            }
        }
    }

    private void markLeaseInvalid(MainLease lease) {
        lease.markInvalid();
        if (connectionSource == null) {
            isUtilityInvalid = true;
        }
    }

    @FunctionalInterface
    private interface TransactionModeRestore extends AutoCloseable {
        @Override
        void close() throws SQLException;
    }

    private <T> T run(Work<T> work, boolean hasDeadline) {
        try {
            return runInternal(work, hasDeadline, false);
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw admissionInterrupted();
        }
    }

    private <T> T runInternal(Work<T> work, boolean hasDeadline, boolean isInterruptible)
            throws InterruptedException {
        OperationContext existing = currentOperation.get();
        boolean isContextOwner = existing == null;
        OperationContext active = isContextOwner ? OperationContext.unrouted(newDeadline()) : existing;
        if (isContextOwner) {
            currentOperation.set(active);
        }
        try {
            if (active.hasMainLease()) {
                return active.isInTransaction()
                        ? runNested(active, active.mainLease(), work, hasDeadline)
                        : transact(active, active.mainLease(), work, hasDeadline);
            }
            MainLease lease = borrowMainLease(active, isInterruptible);
            return runOnLeasedConnection(active, lease, work, hasDeadline);
        } finally {
            if (isContextOwner) {
                currentOperation.remove();
            }
        }
    }

    private <T> T runOnLeasedConnection(
            OperationContext active, MainLease lease, Work<T> work, boolean hasDeadline) {
        RuntimeException failure = null;
        boolean isCompleted = false;
        try {
            T result = transact(active, lease, work, hasDeadline);
            isCompleted = true;
            return result;
        } catch (MilvusClientException | MilvusException | IllegalArgumentException
                | IllegalStateException | UnsupportedOperationException | NullPointerException
                | ArithmeticException | IndexOutOfBoundsException | ClassCastException
                | SecurityException | RejectedExecutionException | CompletionException problem) {
            failure = problem;
            throw problem;
        } finally {
            releaseMainLease(active, failure, isCompleted);
        }
    }

    private MainLease borrowMainLeaseUninterruptibly(OperationContext active) {
        try {
            return borrowMainLease(active, false);
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw admissionInterrupted();
        }
    }

    private static OpenGaussMilvusException admissionInterrupted() {
        return new OpenGaussMilvusException(ErrorCode.CLIENT_ERROR,
                "Interrupted while waiting for JDBC session admission", "HY008", "not_started");
    }

    private MainLease borrowMainLease(OperationContext active, boolean isInterruptible)
            throws InterruptedException {
        synchronized (poolMonitor) {
            while (true) {
                if (isClosedForBorrow()) {
                    throw OpenGaussMilvusException.closed();
                }
                if (isInterruptible && Thread.interrupted()) {
                    throw new InterruptedException("Interrupted while waiting for JDBC session admission");
                }
                if (!idle.isEmpty()) {
                    BaseConnection reused = idle.pollFirst();
                    MainLease lease = new MainLease(reused, new SqlContext(reused, timeoutSeconds));
                    inFlight.add(lease);
                    active.attachLease(lease);
                    return lease;
                }
                if (idle.size() + inFlight.size() + creating < maxConnections) {
                    if (connectionSource == null) {
                        throw OpenGaussMilvusException.closed();
                    }
                    creating++;
                    break;
                }
                long remaining = remainingNanos(active.deadlineNanos());
                try {
                    TimeUnit.NANOSECONDS.timedWait(poolMonitor, Math.min(remaining, WAIT_POLL_NANOS));
                } catch (InterruptedException interrupted) {
                    if (isInterruptible) {
                        throw interrupted;
                    }
                    Thread.currentThread().interrupt();
                    throw admissionInterrupted();
                }
            }
        }
        return finishCreatingMainLease(active, isInterruptible);
    }

    private MainLease finishCreatingMainLease(OperationContext active, boolean isInterruptible)
            throws InterruptedException {
        ConnectionClaim<ConnectionInfo> claim = null;
        boolean isHandedOff = false;
        try {
            claim = acquirePooledConnection(active.deadlineNanos(), isInterruptible);
            synchronized (poolMonitor) {
                creating--;
                isHandedOff = true;
                if (isClosedForBorrow()) {
                    poolMonitor.notifyAll();
                } else {
                    serverVersion = claim.value.version;
                    MainLease lease = new MainLease(claim.connection, new SqlContext(claim.connection, timeoutSeconds));
                    inFlight.add(lease);
                    active.attachLease(lease);
                    poolMonitor.notifyAll();
                    return lease;
                }
            }
            try {
                releaseNative(claim.connection, trackingProperties);
            } catch (SQLException | RuntimeException cleanup) {
                OpenGaussMilvusException closed = OpenGaussMilvusException.closed();
                closed.addSuppressed(JdbcDiagnostics.failure(
                        "JDBC connection cleanup failed", cleanup, "not_started"));
                throw closed;
            }
            throw OpenGaussMilvusException.closed();
        } finally {
            if (!isHandedOff) {
                synchronized (poolMonitor) {
                    creating--;
                    poolMonitor.notifyAll();
                }
            }
        }
    }

    private boolean isClosedForBorrow() {
        return isAdmissionStopped || state != State.OPEN || (connectionSource == null && isUtilityInvalid);
    }

    private void releaseMainLease(
            OperationContext active, RuntimeException activeFailure, boolean isCompleted) {
        MainLease lease = active.mainLease();
        active.detachLease();
        if (lease == null) {
            return;
        }
        boolean shouldDestroy;
        synchronized (poolMonitor) {
            if (connectionSource == null) {
                if (lease.isInvalid()) {
                    isUtilityInvalid = true;
                }
                if (!lease.isReleased()) {
                    idle.addFirst(lease.connection());
                }
                shouldDestroy = false;
            } else if (!lease.isInvalid() && !isAdmissionStopped && state == State.OPEN
                    && idle.size() + inFlight.size() + creating <= maxConnections) {
                idle.addFirst(lease.connection());
                shouldDestroy = false;
            } else {
                shouldDestroy = true;
            }
            if (!shouldDestroy) {
                inFlight.remove(lease);
                poolMonitor.notifyAll();
                return;
            }
        }
        OpenGaussMilvusException failure = null;
        try {
            lease.releaseOnce(trackingProperties);
        } catch (SQLException | RuntimeException cleanup) {
            failure = JdbcDiagnostics.failure("JDBC close failed", cleanup, "unknown");
            handleReleaseCleanupFailure(activeFailure, isCompleted, cleanup);
        } finally {
            synchronized (poolMonitor) {
                if (isAdmissionStopped) {
                    releaseFailure = JdbcDiagnostics.merge(releaseFailure, failure);
                }
                inFlight.remove(lease);
                poolMonitor.notifyAll();
            }
        }
    }

    private static void handleReleaseCleanupFailure(
            Throwable activeFailure, boolean isCompleted, Exception cleanup) {
        if (activeFailure != null) {
            activeFailure.addSuppressed(JdbcDiagnostics.failure(
                    "JDBC connection cleanup failed", cleanup, "unknown"));
            return;
        }
        if (isCompleted) {
            throw JdbcDiagnostics.failure("JDBC close failed", cleanup, "unknown");
        }
    }

    private static long remainingNanos(long deadline) {
        return remainingNanos(deadline, OpenGaussMilvusException.STAGE_EXECUTE);
    }

    private static long remainingNanos(long deadline, String stage) {
        long remaining = deadline - System.nanoTime();
        if (remaining <= 0L) {
            throw admissionTimeout(stage);
        }
        return remaining;
    }

    private ConnectionInfo initializeAndCommit(Connection candidate, long deadline, boolean isReplacement)
            throws SQLException {
        if (deadline != 0L) {
            remainingNanos(deadline, OpenGaussMilvusException.STAGE_CONNECT);
        }
        SqlContext initialization = new SqlContext(candidate, timeoutSeconds);
        initialization.beginOrdinaryDeadline(deadline);
        ConnectionInfo info = initialize(candidate, initialization);
        if (isReplacement && (!schema.equals(info.schema) || !Objects.equals(physicalDatabase, info.database))) {
            throw new SQLException("The replacement JDBC connection targets a different database or schema", "3F000");
        }
        if (deadline != 0L) {
            remainingNanos(deadline, OpenGaussMilvusException.STAGE_CONNECT);
        }
        configureEmptyStrings(candidate, initialization);
        initialization.checkDeadline();
        candidate.commit();
        initialization.checkDeadline();
        return info;
    }

    @FunctionalInterface
    private interface InitializeConnection<T> {
        /**
         * Initializes the acquired connection before ownership is transferred.
         *
         * @param connection acquired connection
         * @param deadline absolute initialization deadline
         * @return initialized metadata
         * @throws SQLException if initialization fails
         */
        T initialize(Connection connection, long deadline) throws SQLException;
    }

    private static final class ConnectionClaim<T> {
        private final BaseConnection connection;
        private final T value;

        private ConnectionClaim(BaseConnection connection, T value) {
            this.connection = connection;
            this.value = value;
        }
    }

    // The worker owns native connections until successful claim or physical release.
    private final class ConnectionAttempt<T> implements Runnable {
        private BaseConnection ownedConnection;
        private boolean isAbandoned;
        private boolean isFinished;
        private ConnectionClaim<T> ready;
        private Throwable problem;
        private final ConnectionSource source;
        private final long deadline;
        private final InitializeConnection<T> initialize;
        private final String failureMessage;

        private ConnectionAttempt(ConnectionSource source, long deadline,
                InitializeConnection<T> initialize, String failureMessage) {
            this.source = source;
            this.deadline = deadline;
            this.initialize = initialize;
            this.failureMessage = failureMessage;
        }

        private synchronized ConnectionClaim<T> await(boolean isInterruptible) throws InterruptedException {
            try {
                while (true) {
                    if (Thread.interrupted()) {
                        throw new InterruptedException("Connection wait interrupted");
                    }
                    if (isAdmissionStopped) {
                        throw OpenGaussMilvusException.closed();
                    }
                    long remaining = remainingNanos(deadline, OpenGaussMilvusException.STAGE_CONNECT);
                    if (ready != null) {
                        ConnectionClaim<T> claim = ready;
                        ownedConnection = null;
                        ready = null;
                        notifyAll();
                        return claim;
                    }
                    if (isFinished) {
                        throw attemptFailure();
                    }
                    TimeUnit.NANOSECONDS.timedWait(this, Math.min(remaining, WAIT_POLL_NANOS));
                }
            } catch (InterruptedException interrupted) {
                if (isInterruptible) {
                    throw interrupted;
                }
                Thread.currentThread().interrupt();
                throw connectWaitInterrupted();
            }
        }

        private OpenGaussMilvusException attemptFailure() {
            if (problem instanceof OpenGaussMilvusException) {
                return (OpenGaussMilvusException) problem;
            }
            return JdbcDiagnostics.failure(failureMessage, problem, "not_started",
                    OpenGaussMilvusException.STAGE_CONNECT);
        }

        private synchronized boolean isAbandoned() {
            return isAbandoned;
        }

        private synchronized void abandon() {
            if (!isFinished) {
                isAbandoned = true;
                notifyAll();
            }
        }

        private synchronized void handoff(T value) throws InterruptedException {
            if (isAbandoned) {
                return;
            }
            ready = new ConnectionClaim<>(ownedConnection, value);
            notifyAll();
            try {
                while (!isAbandoned && ownedConnection != null) {
                    wait();
                }
            } finally {
                // Withdrawing the offer must be atomic with an interrupted wait.
                ready = null;
            }
        }

        @Override
        public void run() {
            boolean isCompleted = false;
            try {
                if (!isAbandoned()) {
                    openAndInitialize();
                }
                isCompleted = true;
            } catch (SQLException | RuntimeException | InterruptedException failure) {
                problem = failure;
                isCompleted = true;
            } finally {
                if (!isCompleted) {
                    problem = new OpenGaussMilvusException(ErrorCode.SERVER_ERROR,
                            "JDBC connection initialization aborted unexpectedly", null, "not_started");
                    closeUnclaimedQuietly();
                }
                finish();
            }
        }

        private void openAndInitialize() throws SQLException, InterruptedException {
            remainingNanos(deadline, OpenGaussMilvusException.STAGE_CONNECT);
            ownedConnection = Objects.requireNonNull(source.open(deadline), "JDBC connection is required");
            Exception failure = null;
            try {
                if (isAbandoned()) {
                    return;
                }
                remainingNanos(deadline, OpenGaussMilvusException.STAGE_CONNECT);
                T value = initialize.initialize(ownedConnection, deadline);
                remainingNanos(deadline, OpenGaussMilvusException.STAGE_CONNECT);
                handoff(value);
            } catch (SQLException | RuntimeException | InterruptedException error) {
                failure = error;
                throw error;
            } finally {
                closeUnclaimedConnection(failure);
            }
        }

        private void closeUnclaimedConnection(Exception failure) throws SQLException {
            try {
                releaseOwnedConnection();
            } catch (SQLException | RuntimeException cleanup) {
                if (failure == null) {
                    throw cleanup;
                }
                failure.addSuppressed(JdbcDiagnostics.failure(
                        "JDBC connection could not be released", cleanup, "not_started"));
            }
        }

        private void closeUnclaimedQuietly() {
            try {
                releaseOwnedConnection();
            } catch (SQLException | RuntimeException ignored) {
                // Best-effort cleanup during abnormal non-Exception termination.
            }
        }

        private void releaseOwnedConnection() throws SQLException {
            if (ownedConnection != null) {
                BaseConnection retired = ownedConnection;
                ownedConnection = null;
                releaseNative(retired, trackingProperties);
            }
        }

        private void finish() {
            synchronized (this) {
                ready = null;
                isFinished = true;
                notifyAll();
            }
            synchronized (openerMonitor) {
                activeAttempts.remove(this);
                openerMonitor.notifyAll();
            }
        }
    }

    /**
     * Physically terminates a native connection and releases its local tracker reference.
     *
     * @param nativeConnection uniquely owned native connection
     * @param tracking frozen non-credential tracker settings
     * @throws SQLException if local JDBC cleanup fails
     */
    public static void releaseNative(BaseConnection nativeConnection, Properties tracking) throws SQLException {
        QueryExecutor executor = nativeConnection.getQueryExecutor();
        try {
            executor.abort();
        } finally {
            try {
                nativeConnection.close();
            } finally {
                GlobalConnectionTracker.releaseConnectionReference(executor, tracking);
            }
        }
    }

    private <T> T runNested(OperationContext active, MainLease lease, Work<T> work, boolean hasDeadline) {
        active.enterTransaction();
        try {
            SqlContext sql = lease.sql();
            sql.checkDeadline();
            if (hasDeadline && !sql.isBounded()) {
                sql.beginDeadline(active.deadlineNanos());
            }
            T result = work.run(sql);
            sql.checkDeadline();
            return result;
        } catch (SQLException failure) {
            String message = JdbcDiagnostics.isTimeout(failure)
                    ? "JDBC request timed out" : "JDBC transaction did not complete reliably";
            throw JdbcDiagnostics.failure(ErrorCode.SERVER_ERROR, message, failure, "rolled_back",
                    OpenGaussMilvusException.STAGE_EXECUTE);
        } finally {
            active.exitTransaction();
        }
    }

    private <T> T transact(OperationContext active, MainLease lease, Work<T> work, boolean hasDeadline) {
        boolean isCommitting = false;
        boolean isCompleted = false;
        active.enterTransaction();
        try {
            SqlContext sql = lease.sql();
            beginTransactionDeadline(sql, hasDeadline, active.deadlineNanos());
            NamespaceResolver resolver = namespaceResolver;
            if (active.isRouted() && resolver != null) {
                active.setTransactionSchema(resolver.resolve(sql, active.effectiveDatabase()));
            }
            T result = work.run(sql);
            sql.checkDeadline();
            isCommitting = true;
            lease.connection().commit();
            active.setLastTransactionUnknown(false);
            isCompleted = true;
            return result;
        } catch (SQLException | RuntimeException failure) {
            isCompleted = true;
            throw abort(active, lease, failure, isCommitting);
        } finally {
            if (!isCompleted) {
                abortOnUnexpectedExit(active, lease, isCommitting);
            }
            lease.sql().endDeadline();
            active.setTransactionSchema(null);
            active.exitTransaction();
        }
    }

    private void beginTransactionDeadline(SqlContext sql, boolean hasDeadline, long deadline) throws SQLException {
        if (hasDeadline) {
            sql.beginDeadline(deadline);
            return;
        }
        if (connectionSource != null) {
            sql.beginOrdinaryDeadline(deadline);
        }
    }

    private void abortOnUnexpectedExit(OperationContext active, MainLease lease, boolean isCommitting) {
        Optional<Exception> cleanup = rollbackFailure(lease.connection());
        boolean isUnknown = isCommitting || cleanup.isPresent();
        markLeaseInvalid(lease);
        active.setLastTransactionUnknown(isUnknown);
    }

    private RuntimeException abort(
            OperationContext active, MainLease lease, Exception failure, boolean isCommitting) {
        Exception cleanup = rollbackFailure(lease.connection()).orElse(null);
        boolean isUnknown = isCommitting || cleanup != null;
        Throwable root = (failure instanceof OpenGaussMilvusException && failure.getCause() instanceof SQLException)
                ? failure.getCause()
                : failure;
        boolean isLost = (failure instanceof OpenGaussMilvusException
                && ((OpenGaussMilvusException) failure).isConnectionLost())
                || JdbcDiagnostics.isConnectionFailure(root);
        if (isUnknown || isLost) {
            markLeaseInvalid(lease);
        }
        active.setLastTransactionUnknown(isUnknown);
        String outcome = isUnknown ? "unknown" : "rolled_back";
        String stage = isCommitting
                ? OpenGaussMilvusException.STAGE_COMMIT
                : OpenGaussMilvusException.STAGE_EXECUTE;
        String fallbackSqlState = cleanup instanceof SQLException ? ((SQLException) cleanup).getSQLState() : null;
        String message = JdbcDiagnostics.isTimeout(failure)
                ? "JDBC request timed out" : "JDBC transaction did not complete reliably";
        OpenGaussMilvusException diagnostic = JdbcDiagnostics.classify(
                message, failure, fallbackSqlState, outcome, stage);
        if (cleanup != null) {
            diagnostic.addSuppressed(JdbcDiagnostics.failure(
                    "JDBC rollback could not be confirmed", cleanup, "unknown", stage));
        }
        if (isUnknown || failure instanceof SQLException) {
            return diagnostic;
        }
        return RuntimeException.class.cast(failure);
    }

    private Optional<Exception> rollbackFailure(BaseConnection target) {
        try {
            target.rollback();
            return Optional.empty();
        } catch (SQLException | RuntimeException failure) {
            return Optional.of(failure);
        }
    }

    /**
     * Returns the connected database version.
     *
     * @return the JDBC database metadata version
     */
    public String getServerVersion() {
        return run(sql -> serverVersion);
    }

    /**
     * Returns the frozen transaction schema for the active operation, or the initial physical schema.
     *
     * @return the active frozen namespace or initial schema
     */
    public String getSchema() {
        OperationContext active = currentOperation.get();
        if (active != null && active.transactionSchema() != null) {
            return active.transactionSchema();
        }
        return schema;
    }

    /**
     * Reports whether new operations are rejected.
     *
     * @return whether new client operations are rejected
     */
    public boolean isClosed() {
        return isAdmissionStopped || state == State.CLOSED
                || (connectionSource == null && isUtilityInvalid);
    }

    /**
     * Reports whether the last transaction on the current operation ended with an unknown commit outcome.
     *
     * @return whether the last transaction commit outcome could not be confirmed
     */
    public boolean wasLastTransactionUnknown() {
        OperationContext active = currentOperation.get();
        if (active != null) {
            return active.isLastTransactionUnknown();
        }
        return isUtilityInvalid;
    }

    /**
     * Step 1 of close: prevents new requests from entering while client shutdown drains owned work.
     */
    public void stopAdmission() {
        isAdmissionStopped = true;
        synchronized (poolMonitor) {
            poolMonitor.notifyAll();
        }
        synchronized (openerMonitor) {
            openerMonitor.notifyAll();
        }
    }

    /**
     * Step 3 of close: waits up to the configured timeout for in-flight main pool leases to
     * finish, force-aborting remaining physical connections if the drain budget expires.
     *
     * @return any close/abort failure captured while draining, or null when clean
     */
    public OpenGaussMilvusException drainInFlightLeases() {
        stopAdmission();
        abandonAllAttempts();
        waitForPoolDrain(deadlineAfter(timeoutSeconds), true);
        List<MainLease> stuck;
        synchronized (poolMonitor) {
            stuck = new ArrayList<>(inFlight);
        }
        OpenGaussMilvusException failure = null;
        if (!stuck.isEmpty()) {
            for (MainLease lease : stuck) {
                try {
                    lease.forceAbort(trackingProperties);
                } catch (SQLException | RuntimeException problem) {
                    failure = JdbcDiagnostics.merge(failure,
                            JdbcDiagnostics.failure("JDBC close abort failed", problem, "unknown"));
                }
            }
            waitForPoolDrain(System.nanoTime() + POST_ABORT_SETTLE_NANOS, false);
        }
        synchronized (poolMonitor) {
            failure = JdbcDiagnostics.merge(failure, releaseFailure);
            releaseFailure = null;
            return failure;
        }
    }

    private void waitForPoolDrain(long deadline, boolean shouldWaitCreating) {
        synchronized (poolMonitor) {
            while (!inFlight.isEmpty() || (shouldWaitCreating && creating > 0)) {
                long remaining = deadline - System.nanoTime();
                if (remaining <= 0L) {
                    break;
                }
                try {
                    TimeUnit.NANOSECONDS.timedWait(poolMonitor, Math.min(remaining, WAIT_POLL_NANOS));
                } catch (InterruptedException interrupted) {
                    Thread.currentThread().interrupt();
                    break;
                }
            }
        }
    }

    /**
     * Step 4 of close: closes all active utility connections, shuts down the opener executor,
     * and releases every idle main pool connection.
     *
     * @return any close failure captured while releasing connections, or null when clean
     */
    public OpenGaussMilvusException closeAllConnections() {
        stopAdmission();
        List<BaseConnection> pooledToClose;
        synchronized (poolMonitor) {
            if (state == State.CLOSED) {
                pooledToClose = Collections.emptyList();
            } else {
                state = State.CLOSED;
                pooledToClose = new ArrayList<>(idle);
                idle.clear();
                poolMonitor.notifyAll();
            }
        }
        abandonAllAttempts();
        synchronized (openerMonitor) {
            if (openerExecutor != null) {
                openerExecutor.shutdown();
            }
            openerMonitor.notifyAll();
        }
        OpenGaussMilvusException closeFailure = null;
        List<UtilityLease> utilities;
        synchronized (activeUtilities) {
            utilities = new ArrayList<>(activeUtilities);
        }
        for (UtilityLease utility : utilities) {
            try {
                utility.close();
            } catch (OpenGaussMilvusException failure) {
                closeFailure = JdbcDiagnostics.merge(closeFailure, failure);
            }
        }
        for (BaseConnection pooled : pooledToClose) {
            try {
                releaseNative(pooled, trackingProperties);
            } catch (SQLException | RuntimeException failure) {
                closeFailure = JdbcDiagnostics.merge(closeFailure,
                        JdbcDiagnostics.failure("JDBC close failed", failure, "not_started"));
            }
        }
        return closeFailure;
    }

    private void abandonAllAttempts() {
        List<ConnectionAttempt<?>> snapshot;
        synchronized (openerMonitor) {
            snapshot = new ArrayList<>(activeAttempts);
        }
        for (ConnectionAttempt<?> attempt : snapshot) {
            attempt.abandon();
        }
        synchronized (openerMonitor) {
            openerMonitor.notifyAll();
        }
    }

    /**
     * Stops admission, drains or aborts in-flight leases, and closes all owned connections.
     */
    @Override
    public void close() {
        stopAdmission();
        OpenGaussMilvusException failure = drainInFlightLeases();
        failure = JdbcDiagnostics.merge(failure, closeAllConnections());
        if (failure != null) {
            throw failure;
        }
    }
}
