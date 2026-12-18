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

import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.schema.Checks;
import org.slf4j.LoggerFactory;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.function.Supplier;

/**
 * Runs asynchronous reads on a bounded concurrent worker pool with a bounded waiting queue.
 *
 * @since 0.1.0
 */
public final class ExecutionScheduler implements AutoCloseable {
    private static final long WORKER_IDLE_SECONDS = 10L;

    private final ThreadPoolExecutor executor;
    private final List<Runnable> abandoned = new ArrayList<>();
    private boolean isClosed;

    /**
     * Creates a single-worker bounded read executor.
     *
     * @param capacity maximum waiting requests
     * @param timeoutSeconds synchronous execution timeout, validated by the client
     */
    public ExecutionScheduler(int capacity, int timeoutSeconds) {
        this(1, capacity, timeoutSeconds);
    }

    /**
     * Creates a bounded concurrent read executor matching the main connection pool limit.
     *
     * @param concurrency positive maximum concurrent worker threads
     * @param capacity positive maximum queued waiting requests
     * @param timeoutSeconds positive synchronous execution timeout, validated by the client
     */
    public ExecutionScheduler(int concurrency, int capacity, int timeoutSeconds) {
        Checks.require(concurrency > 0 && capacity > 0 && timeoutSeconds > 0,
                "Positive async bounds are required");
        executor = new ThreadPoolExecutor(
                concurrency,
                concurrency,
                WORKER_IDLE_SECONDS,
                TimeUnit.SECONDS,
                new ArrayBlockingQueue<>(capacity),
                action -> {
                    Thread thread = new Thread(action, "opengauss-milvus-async");
                    thread.setDaemon(true);
                    thread.setUncaughtExceptionHandler((worker, failure) ->
                            LoggerFactory.getLogger(ExecutionScheduler.class)
                                    .error("Uncaught asynchronous worker failure"));
                    return thread;
                });
        executor.allowCoreThreadTimeOut(true);
    }

    /**
     * Submits a read operation to the owned worker.
     *
     * @param operation synchronous operation to execute
     * @param <T> response type
     * @return standard future; cancellation does not cancel JDBC work
     */
    public synchronized <T> CompletableFuture<T> submit(Supplier<T> operation) {
        Task<T> task = new Task<>(operation);
        if (isClosed) {
            task.reject(OpenGaussMilvusException.closed());
        } else {
            try {
                executor.execute(task);
            } catch (RejectedExecutionException full) {
                task.reject(full);
            }
        }
        return task.future;
    }

    /**
     * Stops admission and removes queued work without running completion callbacks.
     */
    public synchronized void stopAdmission() {
        isClosed = true;
        executor.shutdown();
        executor.getQueue().drainTo(abandoned);
    }

    /**
     * Completes removed requests after the client has released SQL resources.
     */
    @Override
    public void close() {
        List<Runnable> pending;
        synchronized (this) {
            stopAdmission();
            pending = new ArrayList<>(abandoned);
            abandoned.clear();
        }
        for (Runnable request : pending) {
            ((Task<?>) request).reject(OpenGaussMilvusException.closed());
        }
    }

    private static final class Task<T> implements Runnable {
        private final Supplier<T> operation;
        private final CompletableFuture<T> future = new CompletableFuture<>();

        private Task(Supplier<T> operation) {
            this.operation = operation;
        }

        private void reject(Throwable failure) {
            future.completeExceptionally(failure);
        }

        @Override
        public void run() {
            if (future.isCancelled()) {
                return;
            }
            boolean isCompleted = false;
            try {
                T value = operation.get();
                future.complete(value);
                isCompleted = true;
            } catch (MilvusClientException | MilvusException | IllegalArgumentException
                    | IllegalStateException | UnsupportedOperationException | NullPointerException
                    | ArithmeticException | IndexOutOfBoundsException | ClassCastException
                    | SecurityException | RejectedExecutionException | CompletionException failure) {
                future.completeExceptionally(failure);
                isCompleted = true;
            } finally {
                if (!isCompleted) {
                    future.completeExceptionally(new OpenGaussMilvusException(
                            ErrorCode.SERVER_ERROR,
                            "Asynchronous read aborted unexpectedly",
                            null,
                            "unknown"));
                }
            }
        }
    }
}
