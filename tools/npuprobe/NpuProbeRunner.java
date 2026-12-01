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
package io.leicart.style.probe;

import android.content.Context;

import java.io.File;
import java.io.FileOutputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;

import io.leicart.style.RuntimeLogger;

/**
 * Isolated child-process launcher for {@code libnpuprobe_exec.so}.
 *
 * <p>Spawns the PIE probe binary inside {@code nativeLibraryDir} with child-only environment
 * variables, bounded timeout, and capped output logging so native crashes or driver hangs
 * cannot affect the host application process.</p>
 */
public final class NpuProbeRunner {

    private static final String TAG = "NPUPROBE";
    private static final String EXEC_NAME = "libnpuprobe_exec.so";
    private static final long DEFAULT_TIMEOUT_MS = 180000L;
    private static final long LOG_MAX_BYTES = 256L * 1024L;

    public static final class Result {
        public final boolean started;
        public final boolean finished;
        public final boolean timedOut;
        public final int exitCode;
        public final File outputFile;

        Result(boolean started, boolean finished, boolean timedOut, int exitCode, File outputFile) {
            this.started = started;
            this.finished = finished;
            this.timedOut = timedOut;
            this.exitCode = exitCode;
            this.outputFile = outputFile;
        }
    }

    private NpuProbeRunner() {
    }

    /**
     * Runs the PIE probe asynchronously on a low-priority background thread.
     */
    public static void runAsync(
            final Context ctx,
            final String targetLib,
            final String csvSymbols,
            final Map<String, String> extraEnv) {
        Thread th = new Thread(new Runnable() {
            @Override
            public void run() {
                runSync(ctx, targetLib, csvSymbols, extraEnv, DEFAULT_TIMEOUT_MS);
            }
        }, "npuprobe-runner");
        th.setPriority(Thread.MIN_PRIORITY);
        th.start();
    }

    public static Result runSync(
            Context ctx,
            String targetLib,
            String csvSymbols,
            Map<String, String> extraEnv,
            long timeoutMs) {
        if (ctx == null) {
            RuntimeLogger.e(TAG, "Context is null");
            return new Result(false, false, false, -1, null);
        }
        String libDir = ctx.getApplicationInfo().nativeLibraryDir;
        File workDir = ctx.getExternalFilesDir(null);
        if (workDir == null) {
            workDir = ctx.getFilesDir();
        }
        File execFile = new File(libDir, EXEC_NAME);
        if (!execFile.exists()) {
            RuntimeLogger.e(TAG, "Missing probe executable: " + execFile.getAbsolutePath());
            return new Result(false, false, false, -1, null);
        }

        File outFile = new File(workDir, "npuprobe.out");
        capLog(outFile);

        List<String> cmd = new ArrayList<String>();
        cmd.add(execFile.getAbsolutePath());
        cmd.add(libDir);
        cmd.add(workDir.getAbsolutePath());
        if (targetLib != null && !targetLib.isEmpty()) {
            cmd.add(targetLib);
            if (csvSymbols != null && !csvSymbols.isEmpty()) {
                cmd.add(csvSymbols);
            }
        }

        try {
            ProcessBuilder pb = new ProcessBuilder(cmd);
            if (extraEnv != null) {
                pb.environment().putAll(extraEnv);
            }
            pb.redirectErrorStream(true);
            pb.redirectOutput(ProcessBuilder.Redirect.appendTo(outFile));
            Process p = pb.start();
            boolean done = p.waitFor(timeoutMs, TimeUnit.MILLISECONDS);
            if (!done) {
                p.destroyForcibly();
                RuntimeLogger.w(TAG, "Probe timed out after " + timeoutMs + "ms");
                return new Result(true, false, true, -1, outFile);
            }
            int code = p.exitValue();
            RuntimeLogger.i(TAG, "Probe finished exitCode=" + code + " out=" + outFile.getAbsolutePath());
            return new Result(true, true, false, code, outFile);
        } catch (Throwable t) {
            RuntimeLogger.e(TAG, "Probe spawn failed", t);
            return new Result(false, false, false, -1, outFile);
        }
    }

    private static void capLog(File f) {
        try {
            if (f.exists() && f.length() > LOG_MAX_BYTES) {
                FileOutputStream fo = new FileOutputStream(f, false);
                try {
                    fo.write("[TRUNCATED: previous log exceeded 256KB]\n".getBytes("UTF-8"));
                    fo.flush();
                } finally {
                    fo.close();
                }
            }
        } catch (Throwable ignored) {
        }
    }
}
