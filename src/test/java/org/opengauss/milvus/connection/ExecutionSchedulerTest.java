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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;
import org.junit.Test;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.BrokenBarrierException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Checks ordinary future results, bounded admission and closure.
 *
 * @since 0.1.0
 */
public class ExecutionSchedulerTest {
    @Test
    public void resultsErrorsAndBoundedQueue() throws Exception {
        CountDownLatch entered = new CountDownLatch(1);
        CountDownLatch release = new CountDownLatch(1);
        try (ExecutionScheduler scheduler = new ExecutionScheduler(1, 3)) {
            CompletableFuture<Integer> active = blockedWork(scheduler, entered, release, 7, true);
            try {
                assertTrue(entered.await(3, TimeUnit.SECONDS));
                CompletableFuture<Integer> queued = scheduler.submit(() -> 8);
                assertThrows(ExecutionException.class,
                        () -> scheduler.submit(() -> 9).get(3, TimeUnit.SECONDS));
                release.countDown();
                assertEquals(Integer.valueOf(7), active.get(3, TimeUnit.SECONDS));
                assertEquals(Integer.valueOf(8), queued.get(3, TimeUnit.SECONDS));
                IllegalArgumentException cause = new IllegalArgumentException("invalid request");
                ExecutionException failure = assertThrows(ExecutionException.class,
                        () -> scheduler.submit(() -> {
                            throw cause;
                        }).get(3, TimeUnit.SECONDS));
                assertSame(cause, failure.getCause());
            } finally {
                release.countDown();
            }
        }
    }

    @Test
    public void closeRejectsNewWork() throws Exception {
        ExecutionScheduler scheduler = new ExecutionScheduler(1, 3);
        scheduler.close();
        assertThrows(ExecutionException.class,
                () -> scheduler.submit(() -> 1).get(3, TimeUnit.SECONDS));
        scheduler.close();
    }
    @Test
    public void concurrentWorkersRunInParallelAndRespectBoundedQueueCapacity() throws Exception {
        int concurrency = 4;
        int queueCapacity = 2;
        CyclicBarrier allRunning = new CyclicBarrier(concurrency);
        CountDownLatch releaseWorkers = new CountDownLatch(1);
        CountDownLatch workersEntered = new CountDownLatch(concurrency);
        AtomicInteger maxConcurrent = new AtomicInteger();
        AtomicInteger active = new AtomicInteger();
        try (ExecutionScheduler scheduler = new ExecutionScheduler(concurrency, queueCapacity, 5)) {
            List<CompletableFuture<Integer>> running = new ArrayList<>();
            for (int i = 0; i < concurrency; i++) {
                int id = i;
                running.add(scheduler.submit(() -> {
                    int now = active.incrementAndGet();
                    maxConcurrent.accumulateAndGet(now, Math::max);
                    workersEntered.countDown();
                    try {
                        allRunning.await(3, TimeUnit.SECONDS);
                        assertTrue(releaseWorkers.await(3, TimeUnit.SECONDS));
                    } catch (InterruptedException | BrokenBarrierException | TimeoutException failure) {
                        throw new IllegalStateException(failure);
                    } finally {
                        active.decrementAndGet();
                    }
                    return id;
                }));
            }
            assertTrue(workersEntered.await(3, TimeUnit.SECONDS));
            assertEquals(concurrency, maxConcurrent.get());
            List<CompletableFuture<Integer>> queued = new ArrayList<>();
            for (int i = 0; i < queueCapacity; i++) {
                int value = 100 + i;
                queued.add(scheduler.submit(() -> value));
            }
            // Queue is full (4 running + 2 queued): 7th submission must be rejected immediately.
            assertThrows(ExecutionException.class,
                    () -> scheduler.submit(() -> 999).get(2, TimeUnit.SECONDS));
            releaseWorkers.countDown();
            for (int i = 0; i < concurrency; i++) {
                assertEquals(Integer.valueOf(i), running.get(i).get(3, TimeUnit.SECONDS));
            }
            for (int i = 0; i < queueCapacity; i++) {
                assertEquals(Integer.valueOf(100 + i), queued.get(i).get(3, TimeUnit.SECONDS));
            }
        }
    }

    @Test
    public void stoppingAdmissionRemovesQueuedWork() throws Exception {
        ExecutionScheduler scheduler = new ExecutionScheduler(1, 3);
        CountDownLatch entered = new CountDownLatch(1);
        CountDownLatch release = new CountDownLatch(1);
        CompletableFuture<Integer> active = blockedWork(scheduler, entered, release, 1, false);
        try {
            rejectQueuedWorkOnClose(scheduler, entered);
        } finally {
            release.countDown();
            scheduler.close();
        }
        assertEquals(Integer.valueOf(1), active.get(3, TimeUnit.SECONDS));
    }
    private static void rejectQueuedWorkOnClose(ExecutionScheduler scheduler, CountDownLatch entered)
            throws InterruptedException {
        assertTrue(entered.await(3, TimeUnit.SECONDS));
        CompletableFuture<Integer> queued = scheduler.submit(() -> {
            throw new AssertionError("Closed queue executed work");
        });
        scheduler.stopAdmission();
        scheduler.close();
        assertThrows(ExecutionException.class, () -> queued.get(3, TimeUnit.SECONDS));
    }

    private static CompletableFuture<Integer> blockedWork(ExecutionScheduler scheduler,
            CountDownLatch entered, CountDownLatch release, int value, boolean shouldRequireRelease) {
        return scheduler.submit(() -> {
            entered.countDown();
            try {
                boolean isReleased = release.await(3, TimeUnit.SECONDS);
                if (shouldRequireRelease && !isReleased) {
                    throw new AssertionError("Worker was not released");
                }
            } catch (InterruptedException failure) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException(failure);
            }
            return value;
        });
    }
}
