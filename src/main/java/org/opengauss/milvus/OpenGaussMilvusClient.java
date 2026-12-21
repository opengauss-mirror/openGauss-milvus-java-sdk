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

import io.milvus.grpc.LoadState;
import io.milvus.v2.exception.ErrorCode;
import io.milvus.v2.service.collection.CollectionService;
import io.milvus.v2.service.collection.request.AddCollectionFieldReq;
import io.milvus.v2.service.collection.request.AlterCollectionFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.DescribeCollectionReq;
import io.milvus.v2.service.collection.request.DropCollectionFieldReq;
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.collection.request.GetCollectionStatsReq;
import io.milvus.v2.service.collection.request.GetLoadStateReq;
import io.milvus.v2.service.collection.request.HasCollectionReq;
import io.milvus.v2.service.collection.request.LoadCollectionReq;
import io.milvus.v2.service.collection.request.RefreshLoadReq;
import io.milvus.v2.service.collection.request.ReleaseCollectionReq;
import io.milvus.v2.service.collection.request.RenameCollectionReq;
import io.milvus.v2.service.collection.request.TruncateCollectionReq;
import io.milvus.v2.service.collection.response.DescribeCollectionResp;
import io.milvus.v2.service.collection.response.GetCollectionStatsResp;
import io.milvus.v2.service.collection.response.GetLoadStateResp;
import io.milvus.v2.service.collection.response.ListCollectionsResp;
import io.milvus.v2.service.database.request.CreateDatabaseReq;
import io.milvus.v2.service.database.request.DescribeDatabaseReq;
import io.milvus.v2.service.database.request.DropDatabaseReq;
import io.milvus.v2.service.database.response.DescribeDatabaseResp;
import io.milvus.v2.service.database.response.ListDatabasesResp;
import io.milvus.v2.service.index.request.CreateIndexReq;
import io.milvus.v2.service.index.request.DescribeIndexReq;
import io.milvus.v2.service.index.request.DropIndexReq;
import io.milvus.v2.service.index.request.ListIndexesReq;
import io.milvus.v2.service.index.response.DescribeIndexResp;
import io.milvus.v2.service.partition.request.CreatePartitionReq;
import io.milvus.v2.service.partition.request.DropPartitionReq;
import io.milvus.v2.service.partition.request.GetPartitionStatsReq;
import io.milvus.v2.service.partition.request.HasPartitionReq;
import io.milvus.v2.service.partition.request.ListPartitionsReq;
import io.milvus.v2.service.partition.request.LoadPartitionsReq;
import io.milvus.v2.service.partition.request.ReleasePartitionsReq;
import io.milvus.v2.service.partition.response.GetPartitionStatsResp;
import io.milvus.v2.service.utility.request.AlterAliasReq;
import io.milvus.v2.service.utility.request.CreateAliasReq;
import io.milvus.v2.service.utility.request.DescribeAliasReq;
import io.milvus.v2.service.utility.request.DropAliasReq;
import io.milvus.v2.service.utility.request.FlushReq;
import io.milvus.v2.service.utility.request.GetServerVersionReq;
import io.milvus.v2.service.utility.request.ListAliasesReq;
import io.milvus.v2.service.utility.response.DescribeAliasResp;
import io.milvus.v2.service.utility.response.GetServerVersionResp;
import io.milvus.v2.service.utility.response.ListAliasResp;
import io.milvus.v2.service.vector.request.DeleteReq;
import io.milvus.v2.service.vector.request.GetReq;
import io.milvus.v2.service.vector.request.HybridSearchReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.QueryIteratorReq;
import io.milvus.v2.service.vector.request.QueryReq;
import io.milvus.v2.service.vector.request.SearchIteratorReqV2;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.UpsertReq;
import io.milvus.v2.service.vector.response.DeleteResp;
import io.milvus.v2.service.vector.response.GetResp;
import io.milvus.v2.service.vector.response.InsertResp;
import io.milvus.v2.service.vector.response.QueryResp;
import io.milvus.v2.service.vector.response.SearchResp;
import io.milvus.v2.service.vector.response.UpsertResp;

import org.opengauss.Driver;
import org.opengauss.core.BaseConnection;
import org.opengauss.milvus.collection.AliasOperations;
import org.opengauss.milvus.collection.CollectionOperations;
import org.opengauss.milvus.collection.FieldAlter;
import org.opengauss.milvus.connection.ConnectionSocketScope;
import org.opengauss.milvus.connection.ExecutionScheduler;
import org.opengauss.milvus.connection.JdbcDiagnostics;
import org.opengauss.milvus.connection.JdbcSession;
import org.opengauss.milvus.connection.JdbcSession.UtilityLease;
import org.opengauss.milvus.database.NamespaceRouter;
import org.opengauss.milvus.index.IndexInspection;
import org.opengauss.milvus.index.IndexOperations;
import org.opengauss.milvus.iterator.IteratorRegistry;
import org.opengauss.milvus.iterator.OpenGaussQueryIterator;
import org.opengauss.milvus.iterator.OpenGaussSearchIterator;
import org.opengauss.milvus.metadata.SparseFieldUpgrade;
import org.opengauss.milvus.partition.PartitionOperations;
import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.vector.EntityDeleter;
import org.opengauss.milvus.vector.EntityUpserter;
import org.opengauss.milvus.vector.EntityWriter;
import org.opengauss.milvus.vector.HybridExecutor;
import org.opengauss.milvus.vector.QueryIteratorFactory;
import org.opengauss.milvus.vector.QueryReader;
import org.opengauss.milvus.vector.SearchExecutor;
import org.opengauss.milvus.vector.SearchIteratorFactory;

import java.math.BigDecimal;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.SQLException;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.Properties;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.function.Function;
import java.util.function.Supplier;

/**
 * openGauss JDBC client exposing Milvus V2 request and response contracts.
 *
 * @since 0.1.0
 */
public final class OpenGaussMilvusClient implements AutoCloseable {
    private final JdbcSession session;
    private final NamespaceRouter router;
    private final ExecutionScheduler asynchronous;
    private final IteratorRegistry iterators = new IteratorRegistry();
    private final CollectionOperations collectionOps;
    private final FieldAlter fieldAlter;
    private final AliasOperations aliasOps;
    private final PartitionOperations partitionOps;
    private final IndexOperations indexOps;
    private final IndexInspection indexInspection;
    private final QueryReader queryReader;
    private final EntityWriter entityWriter;
    private final EntityUpserter entityUpserter;
    private final EntityDeleter entityDeleter;
    private final SearchExecutor searchExecutor;
    private final HybridExecutor hybridExecutor;
    private final SparseFieldUpgrade sparseUpgrade;
    private final QueryIteratorFactory queryIteratorFactory;
    private final SearchIteratorFactory searchIteratorFactory;

    /**
     * Creates a client backed by the supplied openGauss JDBC configuration.
     *
     * @param config immutable openGauss JDBC settings
     */
    public OpenGaussMilvusClient(JdbcConnectionConfig config) {
        this(deadline -> connect(config, deadline), config.getQueryTimeoutSeconds(),
                config.getConnectTimeoutSeconds(), config.getWriteOptions(),
                config.trackingProperties(), config.getRootSchema(),
                config.getMaxConnections(), config.getAsyncQueueCapacity());
    }

    private OpenGaussMilvusClient(JdbcSession.ConnectionSource source, int timeout, int startup,
            WriteOptions options, Properties tracking, String rootSchema,
            int maxConnections, int asyncQueueCapacity) {
        WriteOptions validatedOptions = Objects.requireNonNull(options, "Write options are required");
        session = new JdbcSession(source, timeout, startup, tracking, rootSchema, maxConnections);
        router = new NamespaceRouter(session);
        asynchronous = new ExecutionScheduler(maxConnections, asyncQueueCapacity, timeout);
        collectionOps = new CollectionOperations(session, validatedOptions);
        fieldAlter = new FieldAlter(session);
        aliasOps = new AliasOperations(session);
        partitionOps = new PartitionOperations(session);
        indexOps = new IndexOperations(session);
        indexInspection = new IndexInspection(session);
        queryReader = new QueryReader(session);
        entityWriter = new EntityWriter(session, validatedOptions);
        entityUpserter = new EntityUpserter(session, validatedOptions);
        entityDeleter = new EntityDeleter(session);
        searchExecutor = new SearchExecutor(session);
        hybridExecutor = new HybridExecutor(session);
        sparseUpgrade = new SparseFieldUpgrade(session);
        queryIteratorFactory = new QueryIteratorFactory(session, iterators);
        searchIteratorFactory = new SearchIteratorFactory(session, iterators, timeout);
    }

    /**
     * Closes this client using the 5-step drain sequence: stop admission, drain queued async
     * reads without execution, wait/abort in-flight main leases, close secondary and pooled
     * connections, and complete drained futures after SQL cleanup finishes.
     */
    @Override
    public void close() {
        session.stopAdmission();
        iterators.stopAdmission();
        asynchronous.stopAdmission();
        OpenGaussMilvusException closeFailure = null;
        try {
            closeFailure = JdbcDiagnostics.merge(closeFailure, session.drainInFlightLeases());
            closeFailure = JdbcDiagnostics.merge(closeFailure, closeIterators().orElse(null));
            closeFailure = JdbcDiagnostics.merge(closeFailure, session.closeAllConnections());
        } finally {
            asynchronous.close();
        }
        if (closeFailure != null) {
            throw closeFailure;
        }
    }

    /**
     * Reports whether this client has stopped accepting new requests.
     *
     * @return whether new operations are rejected
     */
    public boolean isClosed() {
        return session.isClosed();
    }

    /**
     * Returns the connected openGauss database metadata version string.
     *
     * @return database version string
     */
    public String getServerVersion() {
        return session.getServerVersion();
    }

    /**
     * Queries {@code pg_catalog.version()} and returns it inside the Milvus response object.
     *
     * @param request server version request
     * @return server version response
     */
    public GetServerVersionResp getServerVersionV2(GetServerVersionReq request) {
        Checks.require(request != null, "A server version request is required");
        return session.run(
                sql -> sql.query(
                        "SELECT pg_catalog.version()",
                        rows -> {
                            rows.next();
                            return GetServerVersionResp.builder().version(rows.getString(1)).build();
                        }));
    }

    /**
     * Refreshes planner statistics for one managed collection in the current logical database.
     *
     * @param collectionName target collection or alias
     */
    public void analyzeCollection(String collectionName) {
        router.run(null, () -> {
            Checks.name(collectionName);
            boolean hasExecuted = false;
            try (UtilityLease maintenance = new UtilityLease()) {
                maintenance.open(session);
                collectionOps.analyze(collectionName, maintenance);
                hasExecuted = true;
            } catch (OpenGaussMilvusException failure) {
                if (hasExecuted) {
                    throw JdbcDiagnostics.failure(
                            "ANALYZE completed but its connection could not be returned",
                            failure, "committed", OpenGaussMilvusException.STAGE_ANALYZE);
                }
                throw failure;
            }
        });
    }

    /**
     * Checks whether a stored ordinary sparse vector column needs capacity expansion.
     *
     * @param collectionName target collection or alias
     * @param fieldName sparse vector field name
     * @return whether expansion is needed
     */
    public boolean upgradeSparseField(String collectionName, String fieldName) {
        return upgradeSparseField(collectionName, fieldName, null, true);
    }

    /**
     * Validates or executes sparse vector column expansion and writes a new manifest file.
     *
     * @param collectionName target collection or alias
     * @param fieldName sparse vector field name
     * @param manifest destination path for the new manifest when applying
     * @param isDryRun whether to validate without altering storage
     * @return whether expansion is needed or succeeded
     */
    public boolean upgradeSparseField(
            String collectionName, String fieldName, Path manifest, boolean isDryRun) {
        return router.call(null,
                () -> sparseUpgrade.upgrade(collectionName, fieldName, manifest, isDryRun));
    }

    /**
     * Confirms committed SQL writes for explicit managed collections.
     *
     * @param request flush request
     */
    public void flush(FlushReq request) {
        router.run(request.getDatabaseName(), () -> {
            requireExactRequest(request, FlushReq.class);
            Checks.require(
                    request.getWaitFlushedTimeoutMs() != null
                            && request.getWaitFlushedTimeoutMs() >= 0,
                    "Flush wait timeout must be nonnegative");
            collectionOps.flush(request.getCollectionNames());
        });
    }

    /**
     * Opens a query iterator backed by an independent read-only cursor connection.
     *
     * @param request query iterator options
     * @return closeable query iterator
     */
    public OpenGaussQueryIterator queryIterator(QueryIteratorReq request) {
        return router.call(request.getDatabaseName(), () -> queryIteratorFactory.open(request));
    }

    /**
     * Opens a finite bounded search iterator snapshot.
     *
     * @param request search iterator options
     * @return closeable search iterator
     */
    public OpenGaussSearchIterator searchIteratorV2(SearchIteratorReqV2 request) {
        return router.call(request.getDatabaseName(), () -> searchIteratorFactory.open(request));
    }

    /**
     * Submits a hybrid search to the bounded concurrent async read executor.
     *
     * @param request hybrid search request
     * @return future of the search response
     */
    public CompletableFuture<SearchResp> hybridSearchAsync(HybridSearchReq request) {
        return submitRead(request, HybridSearchReq::getDatabaseName, () -> hybridExecutor.search(request));
    }

    /**
     * Submits a vector or BM25 search to the bounded concurrent async read executor.
     *
     * @param request search request
     * @return future of the search response
     */
    public CompletableFuture<SearchResp> searchAsync(SearchReq request) {
        return submitRead(request, SearchReq::getDatabaseName, () -> searchExecutor.search(request));
    }

    /**
     * Submits a filter query to the bounded concurrent async read executor.
     *
     * @param request query request
     * @return future of the query response
     */
    public CompletableFuture<QueryResp> queryAsync(QueryReq request) {
        return submitRead(request, QueryReq::getDatabaseName, () -> queryReader.query(request));
    }

    /**
     * Submits a primary-key lookup to the bounded concurrent async read executor.
     *
     * @param request get request
     * @return future of the get response
     */
    public CompletableFuture<GetResp> getAsync(GetReq request) {
        return submitRead(request, GetReq::getDatabaseName, () -> queryReader.get(request));
    }

    /**
     * Returns the currently selected logical database name.
     *
     * @return active logical database name
     */
    public String currentUsedDatabase() {
        return router.current();
    }

    /**
     * Validates a logical database and atomically switches default routing without draining in-flight calls.
     *
     * @param database target logical database name
     * @throws InterruptedException if interrupted while validating the target database
     */
    public void useDatabase(String database) throws InterruptedException {
        router.use(database);
    }

    /**
     * Lists managed logical databases registered under this client's root schema.
     *
     * @return list of logical database names
     */
    public ListDatabasesResp listDatabases() {
        return router.catalog().list();
    }

    /**
     * Describes one managed logical database.
     *
     * @param request describe database request
     * @return database description response
     */
    public DescribeDatabaseResp describeDatabase(DescribeDatabaseReq request) {
        return router.catalog().describe(request.getDatabaseName());
    }

    /**
     * Creates a managed logical database mapped to an isolated openGauss schema.
     *
     * @param request create database request
     */
    public void createDatabase(CreateDatabaseReq request) {
        router.catalog().create(request);
    }

    /**
     * Drops an empty non-default logical database.
     *
     * @param request drop database request
     */
    public void dropDatabase(DropDatabaseReq request) {
        router.catalog().drop(request.getDatabaseName());
    }

    /**
     * Executes multi-route vector and BM25 hybrid fusion within a single transaction.
     *
     * @param request hybrid search request
     * @return fused search results
     */
    public SearchResp hybridSearch(HybridSearchReq request) {
        Checks.require(request != null, "An official request is required");
        return router.call(request.getDatabaseName(), () -> hybridExecutor.search(request));
    }

    /**
     * Executes vector similarity or BM25 full-text search against openGauss.
     *
     * @param request search request
     * @return search results preserving query group order
     */
    public SearchResp search(SearchReq request) {
        Checks.require(request != null, "An official request is required");
        return router.call(request.getDatabaseName(), () -> searchExecutor.search(request));
    }

    /**
     * Executes a filtered scalar query or count projection.
     *
     * @param request query request
     * @return query results
     */
    public QueryResp query(QueryReq request) {
        Checks.require(request != null, "An official request is required");
        return router.call(request.getDatabaseName(), () -> queryReader.query(request));
    }

    /**
     * Fetches active entity rows by primary keys.
     *
     * @param request get request
     * @return matching rows
     */
    public GetResp get(GetReq request) {
        Checks.require(request != null, "An official request is required");
        return router.call(request.getDatabaseName(), () -> queryReader.get(request));
    }

    /**
     * Inserts validated rows using multi-row batch INSERT or COPY BINARY.
     *
     * @param request insert request
     * @return insert count and input-ordered primary keys
     */
    public InsertResp insert(InsertReq request) {
        return router.call(request.getDatabaseName(), () -> entityWriter.insert(request));
    }

    /**
     * Replaces or partially updates entities atomically by primary key.
     *
     * @param request upsert request
     * @return upsert count and persisted primary keys
     */
    public UpsertResp upsert(UpsertReq request) {
        return router.call(request.getDatabaseName(), () -> entityUpserter.upsert(request));
    }

    /**
     * Deletes entities matching primary keys or a filter expression.
     *
     * @param request delete request
     * @return deleted entity count
     */
    public DeleteResp delete(DeleteReq request) {
        return router.call(request.getDatabaseName(), () -> entityDeleter.delete(request));
    }

    /**
     * Removes all managed rows from a collection while preserving its schema and sequences.
     *
     * @param request truncate request
     */
    public void truncateCollection(TruncateCollectionReq request) {
        router.run(request.getDatabaseName(), () -> {
            requireExactRequest(request, TruncateCollectionReq.class);
            entityDeleter.truncate(request.getCollectionName());
        });
    }

    /**
     * Drops an unloaded registered index without altering collection data.
     *
     * @param request drop index request
     */
    public void dropIndex(DropIndexReq request) {
        router.run(request.getDatabaseName(), () -> indexInspection.drop(request));
    }

    /**
     * Describes registered indexes and their openGauss execution parameters.
     *
     * @param request describe index request
     * @return index description response
     */
    public DescribeIndexResp describeIndex(DescribeIndexReq request) {
        return router.call(request.getDatabaseName(), () -> indexInspection.describe(request));
    }

    /**
     * Lists registered index names for a collection.
     *
     * @param request list indexes request
     * @return registered index names
     */
    public List<String> listIndexes(ListIndexesReq request) {
        return router.call(request.getDatabaseName(), () -> indexInspection.list(request));
    }

    /**
     * Registers and builds requested vector or BM25 indexes.
     *
     * @param request create index request
     */
    public void createIndex(CreateIndexReq request) {
        router.run(request.getDatabaseName(), () -> indexOps.create(request));
    }

    /**
     * Verifies that a loaded collection and its indexes remain readable.
     *
     * @param request refresh load request
     */
    public void refreshLoad(RefreshLoadReq request) {
        router.run(request.getDatabaseName(), () -> indexOps.refresh(request));
    }

    /**
     * Releases logical read availability for a collection.
     *
     * @param request release collection request
     */
    public void releaseCollection(ReleaseCollectionReq request) {
        router.run(request.getDatabaseName(), () -> {
            requireExactRequest(request, ReleaseCollectionReq.class);
            ReleaseCollectionReq defaults = ReleaseCollectionReq.builder().build();
            Checks.require(Objects.equals(request.getAsync(), defaults.getAsync()),
                    "Unsupported parameter: async");
            Checks.require(Objects.equals(request.getTimeout(), defaults.getTimeout()),
                    "Unsupported parameter: timeout");
            indexOps.release(request.getCollectionName());
        });
    }

    /**
     * Enables logical query and search availability for a collection.
     *
     * @param request load collection request
     */
    public void loadCollection(LoadCollectionReq request) {
        router.run(request.getDatabaseName(), () -> indexOps.load(request));
    }

    /**
     * Returns the current load state of a collection or partition as a V2 response.
     *
     * @param request load state request
     * @return load state response
     */
    public GetLoadStateResp getLoadStateV2(GetLoadStateReq request) {
        return GetLoadStateResp.builder()
                .state(getLoadState(request) ? LoadState.LoadStateLoaded : LoadState.LoadStateNotLoad)
                .build();
    }

    /**
     * Returns whether a collection or partition is logically loaded.
     *
     * @param request load state request
     * @return load status flag
     */
    public Boolean getLoadState(GetLoadStateReq request) {
        return router.call(request.getDatabaseName(),
                () -> indexOps.isLoaded(request.getCollectionName(), request.getPartitionName()));
    }

    /**
     * Releases specific partitions from logical read admission.
     *
     * @param request release partitions request
     */
    public void releasePartitions(ReleasePartitionsReq request) {
        router.run(request.getDatabaseName(), () -> partitionOps.release(request));
    }

    /**
     * Loads specific partitions into logical read admission.
     *
     * @param request load partitions request
     */
    public void loadPartitions(LoadPartitionsReq request) {
        router.run(request.getDatabaseName(), () -> partitionOps.load(request));
    }

    /**
     * Returns persisted row statistics for one partition.
     *
     * @param request partition stats request
     * @return partition statistics response
     */
    public GetPartitionStatsResp getPartitionStats(GetPartitionStatsReq request) {
        return router.call(request.getDatabaseName(),
                () -> partitionOps.stats(request.getCollectionName(), request.getPartitionName()));
    }

    /**
     * Lists partition names belonging to a collection.
     *
     * @param request list partitions request
     * @return partition names
     */
    public List<String> listPartitions(ListPartitionsReq request) {
        return router.call(request.getDatabaseName(), () -> partitionOps.list(request.getCollectionName()));
    }

    /**
     * Checks whether a named partition exists in a collection.
     *
     * @param request has partition request
     * @return existence flag
     */
    public Boolean hasPartition(HasPartitionReq request) {
        return router.call(request.getDatabaseName(),
                () -> partitionOps.has(request.getCollectionName(), request.getPartitionName()));
    }

    /**
     * Drops an unloaded named partition and its rows.
     *
     * @param request drop partition request
     */
    public void dropPartition(DropPartitionReq request) {
        router.run(request.getDatabaseName(),
                () -> partitionOps.drop(request.getCollectionName(), request.getPartitionName()));
    }

    /**
     * Creates a named partition within an existing collection.
     *
     * @param request create partition request
     */
    public void createPartition(CreatePartitionReq request) {
        router.run(request.getDatabaseName(),
                () -> partitionOps.create(request.getCollectionName(), request.getPartitionName()));
    }

    /**
     * Describes the target collection currently bound to an alias.
     *
     * @param request describe alias request
     * @return alias description response
     */
    public DescribeAliasResp describeAlias(DescribeAliasReq request) {
        return router.callWithName(request.getDatabaseName(),
                database -> aliasOps.describe(request.getAlias(), database));
    }

    /**
     * Lists aliases bound to a collection in the target logical database.
     *
     * @param request list aliases request
     * @return alias list response
     */
    public ListAliasResp listAliases(ListAliasesReq request) {
        return router.callWithName(request.getDatabaseName(),
                database -> aliasOps.list(request.getCollectionName(), database));
    }

    /**
     * Drops an alias if present.
     *
     * @param request drop alias request
     */
    public void dropAlias(DropAliasReq request) {
        router.run(request.getDatabaseName(), () -> aliasOps.drop(request.getAlias()));
    }

    /**
     * Atomically retargets an existing alias to another collection in the same logical database.
     *
     * @param request alter alias request
     */
    public void alterAlias(AlterAliasReq request) {
        router.run(request.getDatabaseName(),
                () -> aliasOps.put(request.getCollectionName(), request.getAlias(), true));
    }

    /**
     * Creates a new alias pointing to a collection in the same logical database.
     *
     * @param request create alias request
     */
    public void createAlias(CreateAliasReq request) {
        router.run(request.getDatabaseName(),
                () -> aliasOps.put(request.getCollectionName(), request.getAlias(), false));
    }

    /**
     * Constructs an empty collection schema with official SDK defaults.
     *
     * @return new collection schema instance
     */
    public CreateCollectionReq.CollectionSchema createSchema() {
        return CollectionService.createSchema();
    }

    /**
     * Returns persisted physical version counts for a collection.
     *
     * @param request collection stats request
     * @return collection statistics response
     */
    public GetCollectionStatsResp getCollectionStats(GetCollectionStatsReq request) {
        return router.call(request.getDatabaseName(), () -> collectionOps.stats(request.getCollectionName()));
    }

    /**
     * Lists managed collection names in the currently selected logical database.
     *
     * @return collection list response
     */
    public ListCollectionsResp listCollections() {
        return router.call(null, () -> ListCollectionsResp.builder()
                .collectionNames(collectionOps.list())
                .build());
    }

    /**
     * Checks whether a collection or alias exists in the target logical database.
     *
     * @param request has collection request
     * @return existence flag
     */
    public Boolean hasCollection(HasCollectionReq request) {
        return router.call(request.getDatabaseName(), () -> collectionOps.has(request.getCollectionName()));
    }

    /**
     * Describes schema, fields, functions, and metadata for one collection.
     *
     * @param request describe collection request
     * @return collection description response
     */
    public DescribeCollectionResp describeCollection(DescribeCollectionReq request) {
        return router.callWithName(request.getDatabaseName(), database -> {
            requireExactRequest(request, DescribeCollectionReq.class);
            DescribeCollectionReq defaults = DescribeCollectionReq.builder().build();
            Checks.require(Objects.equals(request.getCollectionId(), defaults.getCollectionId()),
                    "Unsupported parameter: collectionId");
            return collectionOps.describe(request.getCollectionName(), database);
        });
    }

    /**
     * Renames a collection within the same logical database while preserving aliases.
     *
     * @param request rename collection request
     */
    public void renameCollection(RenameCollectionReq request) {
        router.callWithName(request.getDatabaseName(), database -> {
            String target = request.getTargetDbName();
            Checks.require(
                    target == null || target.isEmpty() || database.equals(target),
                    "Cross-database collection rename is not supported");
            aliasOps.rename(request.getCollectionName(), request.getNewCollectionName());
            return Boolean.TRUE;
        });
    }

    /**
     * Drops an unprotected scalar field from a collection.
     *
     * @param request drop collection field request
     */
    public void dropCollectionField(DropCollectionFieldReq request) {
        router.run(request.getDatabaseName(), () -> fieldAlter.drop(request));
    }

    /**
     * Alters supported scalar field properties such as VARCHAR max length.
     *
     * @param request alter collection field request
     */
    public void alterCollectionField(AlterCollectionFieldReq request) {
        router.run(request.getDatabaseName(), () -> fieldAlter.alter(request));
    }

    /**
     * Adds a nullable or default-backed scalar field to an existing collection.
     *
     * @param request add collection field request
     */
    public void addCollectionField(AddCollectionFieldReq request) {
        router.run(request.getDatabaseName(), () -> fieldAlter.add(request));
    }

    /**
     * Drops a collection, its owned sequences/BM25 corpus, and catalog metadata.
     *
     * @param request drop collection request
     */
    public void dropCollection(DropCollectionReq request) {
        router.run(request.getDatabaseName(), () -> {
            requireExactRequest(request, DropCollectionReq.class);
            DropCollectionReq defaults = DropCollectionReq.builder().build();
            Checks.require(Objects.equals(request.getAsync(), defaults.getAsync()),
                    "Unsupported parameter: async");
            Checks.require(Objects.equals(request.getTimeout(), defaults.getTimeout()),
                    "Unsupported parameter: timeout");
            collectionOps.drop(request.getCollectionName());
        });
    }

    /**
     * Creates a managed collection (quick or explicit schema) in the target logical database.
     *
     * @param request create collection request
     */
    public void createCollection(CreateCollectionReq request) {
        router.run(request.getDatabaseName(), () -> collectionOps.create(request));
    }

    private static BaseConnection connect(JdbcConnectionConfig config, long deadline) {
        Properties properties = config.connectionProperties();
        try (ConnectionSocketScope scope = ConnectionSocketScope.open(properties)) {
            applyLoginTimeout(properties, deadline, config.getConnectTimeoutSeconds());
            Connection connected = new Driver().connect(config.getUrl(), properties);
            if (!(connected instanceof BaseConnection)) {
                throw new SQLException("The native openGauss driver is required", "08001");
            }
            return handoff((BaseConnection) connected, scope, config.trackingProperties());
        } catch (SQLException | RuntimeException failure) {
            OpenGaussMilvusException diagnostic = JdbcDiagnostics.failure(ErrorCode.CLIENT_ERROR,
                    "Cannot connect to openGauss; check JDBC settings", failure, "not_started",
                    OpenGaussMilvusException.STAGE_CONNECT);
            for (Throwable cleanup : failure.getSuppressed()) {
                diagnostic.addSuppressed(JdbcDiagnostics.failure(
                        "JDBC connection cleanup failed", cleanup, "not_started",
                        OpenGaussMilvusException.STAGE_CONNECT));
            }
            throw diagnostic;
        } finally {
            properties.clear();
        }
    }

    private static void applyLoginTimeout(Properties properties, long deadline, int connectSeconds)
            throws SQLException {
        long remaining = deadline - System.nanoTime();
        if (remaining <= 0) {
            throw new SQLException("JDBC connection deadline expired before dialing", "HYT00");
        }
        long limitMillis = Math.min(TimeUnit.SECONDS.toMillis(connectSeconds),
                TimeUnit.NANOSECONDS.toMillis(remaining));
        String configured = properties.getProperty("loginTimeout");
        if (configured != null) {
            try {
                long configuredMillis = (long) (Float.parseFloat(configured) * 1000);
                if (configuredMillis > 0) {
                    limitMillis = Math.min(limitMillis, configuredMillis);
                }
            } catch (NumberFormatException ignored) {
                // Keep the SDK deadline when the optional driver setting is malformed.
            }
        }
        properties.setProperty("loginTimeout",
                BigDecimal.valueOf(Math.max(1L, limitMillis), 3).toPlainString());
    }

    private static BaseConnection handoff(
            BaseConnection connected, ConnectionSocketScope scope, Properties tracking)
            throws SQLException {
        boolean isTransferred = false;
        try {
            scope.transfer();
            isTransferred = true;
            return connected;
        } catch (SQLException | RuntimeException failure) {
            isTransferred = true;
            try {
                JdbcSession.releaseNative(connected, tracking);
            } catch (SQLException | RuntimeException cleanup) {
                failure.addSuppressed(JdbcDiagnostics.failure(
                        "JDBC connection could not be returned after socket handoff failed",
                        cleanup, "not_started"));
            }
            throw failure;
        } finally {
            if (!isTransferred) {
                try {
                    JdbcSession.releaseNative(connected, tracking);
                } catch (SQLException | RuntimeException ignored) {
                    // Best-effort cleanup during abnormal termination.
                }
            }
        }
    }

    private static void requireExactRequest(Object request, Class<?> expected) {
        Checks.require(request != null && request.getClass() == expected,
                "Custom request subclasses are unsupported");
    }

    private <R, T> CompletableFuture<T> submitRead(
            R request, Function<R, String> database, Supplier<T> execute) {
        try {
            Checks.require(request != null, "An official request is required");
            if (session.isClosed()) {
                throw OpenGaussMilvusException.closed();
            }
            String route = router.snapshot(database.apply(request));
            return asynchronous.submit(() -> router.call(route, execute));
        } catch (OpenGaussMilvusException failure) {
            CompletableFuture<T> result = new CompletableFuture<>();
            result.completeExceptionally(failure);
            return result;
        }
    }

    private Optional<OpenGaussMilvusException> closeIterators() {
        try {
            iterators.close();
            return Optional.empty();
        } catch (OpenGaussMilvusException failure) {
            return Optional.of(failure);
        }
    }
}
