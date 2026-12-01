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
package io.leicart.style.bench;

import android.content.Context;
import android.os.Build;

import java.io.File;
import java.io.FileOutputStream;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;

import io.leicart.style.RuntimeLogger;

/**
 * On-device ONNX Runtime CPU benchmark probe (zero compile-time ORT dependency via reflection).
 *
 * <p>Measures session load time, 1 warmup run, and 3 timed runs across default threads vs
 * bounded 4 threads using deterministic synthetic tensors. Keep the host app in the foreground
 * while benchmarking; Android background throttling inflates latency by up to ~28x.</p>
 */
public final class OrtBench {

    private static final String TAG = "ORTBENCH";
    private static final int H = 864;
    private static final int W = 1120;

    private OrtBench() {
    }

    /**
     * Runs the benchmark asynchronously against {@code modelFile} and writes a copy of the report
     * to {@code logFile} (nullable).
     */
    public static void runAsync(final File modelFile, final File logFile) {
        Thread th = new Thread(new Runnable() {
            @Override
            public void run() {
                runSync(modelFile, logFile);
            }
        }, "ortbench");
        th.setPriority(Thread.MIN_PRIORITY);
        th.start();
    }

    /**
     * Convenience entry point using {@code <externalFilesDir>/ort_models/styletrans_low_864x1120.onnx}.
     */
    public static void runDefaultAsync(Context ctx) {
        if (ctx == null) {
            return;
        }
        File base = ctx.getExternalFilesDir(null);
        if (base == null) {
            base = ctx.getFilesDir();
        }
        File model = new File(new File(base, "ort_models"), "styletrans_low_864x1120.onnx");
        File logFile = new File(base, "ortbench.log");
        runAsync(model, logFile);
    }

    public static void runSync(File modelFile, File logFile) {
        log(logFile, "==== ORT CPU bench start ====");
        try {
            log(logFile, "abi=" + Build.SUPPORTED_ABIS[0]
                    + " sdk=" + Build.VERSION.SDK_INT
                    + " cores=" + Runtime.getRuntime().availableProcessors()
                    + " maxHeapMB=" + (Runtime.getRuntime().maxMemory() >> 20));
        } catch (Throwable t) {
            log(logFile, "env WARN " + describe(t));
        }

        if (modelFile == null || !modelFile.isFile()) {
            log(logFile, "FAILED: model file not found: " + modelFile);
            return;
        }
        log(logFile, "model=" + modelFile.getAbsolutePath() + " size=" + modelFile.length() + "B");

        long[] defRes = runConfig(modelFile.getAbsolutePath(), "default", logFile);
        if (defRes == null) {
            return;
        }
        if (defRes[0] > 45000L) {
            log(logFile, "SKIP thr sweep: median(default)=" + defRes[0] + "ms > 45000ms");
        } else {
            int cores = Runtime.getRuntime().availableProcessors();
            if (cores > 5) {
                runConfig(modelFile.getAbsolutePath(), "thr4", logFile);
            } else if (cores > 2) {
                runConfig(modelFile.getAbsolutePath(), "thr_auto", logFile);
            } else {
                runConfig(modelFile.getAbsolutePath(), "thr1", logFile);
            }
        }
        log(logFile, "==== ORT CPU bench done ====");
    }

    private static void applyThreads(Object opts, Class<?> cOpts, String tag) throws Exception {
        Method m = cOpts.getMethod("setIntraOpNumThreads", int.class);
        if ("thr4".equals(tag)) {
            m.invoke(opts, Integer.valueOf(4));
        } else if ("thr1".equals(tag)) {
            m.invoke(opts, Integer.valueOf(1));
        } else if ("thr_auto".equals(tag)) {
            int c = Runtime.getRuntime().availableProcessors();
            m.invoke(opts, Integer.valueOf(Math.max(1, c - 1)));
        }
    }

    private static long[] runConfig(String modelPath, String tag, File logFile) {
        Object session = null;
        Object tRgb = null;
        Object tMask = null;
        try {
            Class<?> cEnv = Class.forName("ai.onnxruntime.OrtEnvironment");
            Class<?> cOpts = Class.forName("ai.onnxruntime.OrtSession$SessionOptions");
            Class<?> cSess = Class.forName("ai.onnxruntime.OrtSession");
            Class<?> cTensor = Class.forName("ai.onnxruntime.OnnxTensor");

            Object env = cEnv.getMethod("getEnvironment").invoke(null);
            Object opts = cOpts.getConstructor().newInstance();
            applyThreads(opts, cOpts, tag);

            long t0 = System.currentTimeMillis();
            session = cEnv.getMethod("createSession", String.class, cOpts).invoke(env, modelPath, opts);
            long loadMs = System.currentTimeMillis() - t0;
            log(logFile, "[" + tag + "] load=" + loadMs + "ms");

            try {
                Set<?> in = (Set<?>) cSess.getMethod("getInputNames").invoke(session);
                Set<?> out = (Set<?>) cSess.getMethod("getOutputNames").invoke(session);
                log(logFile, "[" + tag + "] inputs=" + in + " outputs=" + out);
            } catch (Throwable t) {
                log(logFile, "[" + tag + "] names WARN " + describe(t));
            }

            FloatBuffer rgb = makeBuf(3 * H * W, 1234);
            FloatBuffer mask = makeBuf(H * W, 4321);
            Method mk = cTensor.getMethod("createTensor", cEnv, FloatBuffer.class, long[].class);
            tRgb = mk.invoke(null, env, rgb, new long[] { 1L, 3L, (long) H, (long) W });
            tMask = mk.invoke(null, env, mask, new long[] { 1L, 1L, (long) H, (long) W });

            Map<String, Object> feed = new HashMap<String, Object>();
            feed.put("rgb", tRgb);
            feed.put("mask", tMask);

            Method run = cSess.getMethod("run", Map.class);

            long t = System.currentTimeMillis();
            Object r0 = run.invoke(session, feed);
            log(logFile, "[" + tag + "] warmup=" + (System.currentTimeMillis() - t) + "ms");
            closeQuietly(r0);

            long[] runs = new long[3];
            for (int i = 0; i < 3; i++) {
                t = System.currentTimeMillis();
                Object r = run.invoke(session, feed);
                runs[i] = System.currentTimeMillis() - t;
                if (i == 0) {
                    logOutput(r, logFile);
                }
                closeQuietly(r);
                log(logFile, "[" + tag + "] run" + (i + 1) + "=" + runs[i] + "ms");
            }
            long[] sorted = runs.clone();
            Arrays.sort(sorted);
            long med = sorted[1];
            log(logFile, "[" + tag + "] RESULT median=" + med + "ms runs="
                    + runs[0] + "/" + runs[1] + "/" + runs[2] + " load=" + loadMs + "ms");
            return new long[] { med };
        } catch (Throwable t) {
            log(logFile, "[" + tag + "] FAILED: " + describe(t));
            return null;
        } finally {
            closeQuietly(tRgb);
            closeQuietly(tMask);
            closeQuietly(session);
        }
    }

    private static void logOutput(Object result, File logFile) {
        try {
            Object v = Class.forName("ai.onnxruntime.OrtSession$Result")
                    .getMethod("get", int.class).invoke(result, Integer.valueOf(0));
            Object val = v.getClass().getMethod("getValue").invoke(v);
            if (val instanceof float[][][][]) {
                float[][][][] f = (float[][][][]) val;
                log(logFile, "out shape=[" + f.length + "," + f[0].length + ","
                        + f[0][0].length + "," + f[0][0][0].length + "] sample="
                        + f[0][0][0][0]);
            }
        } catch (Throwable t) {
            log(logFile, "out inspect WARN " + describe(t));
        }
    }

    private static FloatBuffer makeBuf(int n, int seed) {
        ByteBuffer bb = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder());
        FloatBuffer fb = bb.asFloatBuffer();
        int x = seed;
        for (int i = 0; i < n; i++) {
            x = x * 1103515245 + 12345;
            int v = (x >>> 16) & 0xFF;
            fb.put(v / 127.5f - 1.0f);
        }
        fb.rewind();
        return fb;
    }

    private static void closeQuietly(Object o) {
        if (o != null) {
            try {
                o.getClass().getMethod("close").invoke(o);
            } catch (Throwable ignored) {
            }
        }
    }

    private static String describe(Throwable t) {
        if (t == null) {
            return "null";
        }
        Throwable c = (t instanceof InvocationTargetException && t.getCause() != null) ? t.getCause() : t;
        return c.getClass().getName() + ": " + c.getMessage();
    }

    private static void log(File logFile, String s) {
        RuntimeLogger.i(TAG, s);
        if (logFile == null) {
            return;
        }
        try {
            FileOutputStream fo = new FileOutputStream(logFile, true);
            try {
                fo.write((s + "\n").getBytes("UTF-8"));
                fo.flush();
            } finally {
                fo.close();
            }
        } catch (Throwable ignored) {
        }
    }
}
