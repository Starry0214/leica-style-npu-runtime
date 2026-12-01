/*
 * Copyright 2026 Leica-Style NPU Runtime Contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package io.leicart.style.ort;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;

/**
 * Lightweight bounded worker pool for parallel strip/tile execution.
 */
public final class TileWorkerPool {

    public static final int THREADS = 6;
    private static volatile ThreadPoolExecutor sExec;

    private TileWorkerPool() {
    }

    private static synchronized ThreadPoolExecutor pool() {
        ThreadPoolExecutor e = sExec;
        if (e == null) {
            e = new ThreadPoolExecutor(
                    THREADS - 1,
                    THREADS - 1,
                    30L,
                    TimeUnit.SECONDS,
                    new LinkedBlockingQueue<Runnable>(),
                    new TileThreadFactory());
            e.allowCoreThreadTimeOut(true);
            sExec = e;
        }
        return e;
    }

    public static void runAll(Runnable[] tasks, int count, CountDownLatch latch) {
        if (count <= 0) {
            return;
        }
        if (count == 1) {
            tasks[0].run();
            return;
        }
        final ThreadPoolExecutor exec = pool();
        for (int i = 0; i < count - 1; i++) {
            final Runnable r = tasks[i];
            try {
                exec.execute(r);
            } catch (Throwable t) {
                r.run();
            }
        }
        tasks[count - 1].run();
        boolean interrupted = false;
        while (true) {
            try {
                latch.await();
                break;
            } catch (InterruptedException ie) {
                interrupted = true;
            }
        }
        if (interrupted) {
            Thread.currentThread().interrupt();
        }
    }
}
