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

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Matrix;
import android.os.Process;

import java.io.File;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import io.leicart.style.HardwareCaps;
import io.leicart.style.ProgressCallback;
import io.leicart.style.RuntimeLogger;

/**
 * T5 非高通/HTP 不兼容机型 fp32 ONNX CPU/XNNPACK 通用执行器（全顶层类，严禁内部类/Lambda）。
 *
 * 严格对齐三阶段风格迁移张量契约：
 *  - 双输入 styletrans_{low|high}_864x1120.onnx: rgb[1,3,864,1120], mask[1,1,864,1120] -> y[1,3,864,1120]
 *  - 单输入 colorfix_544x544.onnx: x6[1,6,544,544] -> y[1,3,544,544]
 *  - 量化域: q = (u8 - 128.0f) / 127.5f ; u8 = clip(round(y * 127.5f + 128.0f), 0, 255)
 *  - 4x INTER_AREA 上采样经实测与 4x4 块复制逐位等价 (max|Delta|=0)，按 tile 坐标 (y>>2, x>>2) 现算省去 36MB 堆占用
 *  - 严格串行：阶段 A styletrans 关闭 session 后再开阶段 B colorfix（batch=1 循环 48 tile）
 */
public final class StyleOrtExecutor {

    private static final String TAG = "StyleOrtExecutor";

    private static final int W4K = 4096;
    private static final int H4K = 3072;
    private static final int NW = 1024;
    private static final int NH = 768;
    private static final int PAD = 48;
    private static final int PW = 1120;
    private static final int PH = 864;
    private static final int TILE = 544;
    static final int STEP = 512;
    private static final int MARGIN = 16;

    private static final float INV_127_5 = 1.0f / 127.5f;
    private static final float ZERO_Q = -128.0f / 127.5f;

    private static final int BUF_SHARED_FLOATS = 3 * PH * PW; // 2,903,040 floats (~11.07 MiB)
    private static final int BUF_MASK_FLOATS = PH * PW;       // 967,680 floats (~3.69 MiB)
    static final int BUF_X6_FLOATS = 6 * TILE * TILE; // 1,775,616 floats (~6.77 MiB)

    private static final float[] ENC_LUT = buildEncLut();

    private static volatile String sLastEp = "cpu";
    private static volatile int sLastThr = 0;
    private static volatile boolean sAllowNnapi = false;
    private static volatile boolean sNnapiBroken = false;
    private static volatile boolean sProvidersLogged = false;
    private static volatile boolean sAllowXnn = true;
    private static volatile int sParWorkers = 1;
    private static final AtomicInteger sTileDone = new AtomicInteger(0);
    private static volatile int sTileTotal = 48;
    private static volatile ProgressCallback sProgress = null;

    static void onColorfixTileDone() {
        int done = sTileDone.incrementAndGet();
        int total = sTileTotal;
        if (total <= 0) {
            total = 48;
        }
        int pct = 50 + (done * 32) / total;
        if (pct > 82) {
            pct = 82;
        }
        reportProgress(pct, "colorfix");
    }

    private static float[] buildEncLut() {
        float[] lut = new float[256];
        for (int i = 0; i < 256; i++) {
            lut[i] = (i - 128.0f) * INV_127_5;
        }
        return lut;
    }

    private StyleOrtExecutor() {
    }

    private static void reportProgress(int pct, String stage) {
        ProgressCallback cb = sProgress;
        if (cb != null) {
            try {
                cb.onProgress(pct, stage);
            } catch (Throwable ignored) {
            }
        }
    }

    public static synchronized boolean apply(Context ctx, Bitmap bmp, int lux, int cct) {
        return apply(ctx, bmp, lux, cct, null);
    }

    public static synchronized boolean apply(
            Context ctx, Bitmap bmp, int lux, int cct, ProgressCallback progress) {
        sProgress = progress;
        if (ctx == null || bmp == null) {
            return false;
        }
        if (!bmp.isMutable() || bmp.getConfig() != Bitmap.Config.ARGB_8888) {
            RuntimeLogger.w(TAG, "unsupported bitmap");
            return false;
        }
        if (!OrtModelAssets.ensureReady(ctx)) {
            RuntimeLogger.e(TAG, "ORT model assets not ready");
            return false;
        }
        String styleName = selectStyleModel(lux, cct);
        File fStyle = OrtModelAssets.modelFile(ctx, styleName);
        File fColor = OrtModelAssets.modelFile(ctx, OrtModelAssets.MODEL_COLORFIX);
        if (fStyle == null || fColor == null || !fStyle.isFile() || !fColor.isFile()) {
            RuntimeLogger.e(TAG, "model files missing");
            return false;
        }
        sAllowNnapi = HardwareCaps.hasFlag(ctx, "ort_nnapi_on.flag") && !sNnapiBroken;
        sAllowXnn = !HardwareCaps.hasFlag(ctx, "ort_xnn_off.flag");
        sParWorkers = resolveParWorkers(ctx);
        boolean rotCcw = isRotCcw(ctx);
        String segPath = resolveSegPath(ctx);
        try {
            return runPipeline(bmp, fStyle.getAbsolutePath(), fColor.getAbsolutePath(), segPath, styleName, rotCcw);
        } finally {
            sProgress = null;
        }
    }

    private static int resolveParWorkers(Context ctx) {
        if (HardwareCaps.hasFlag(ctx, "ort_par2.flag")) {
            return 2;
        }
        return 1;
    }

    private static boolean isRotCcw(Context ctx) {
        if (HardwareCaps.hasFlag(ctx, "ort_rot_cw.flag")) {
            return false;
        }
        return true;
    }

    private static String resolveSegPath(Context ctx) {
        if (HardwareCaps.hasFlag(ctx, "ort_mask_off.flag")) {
            return null;
        }
        File fSeg = OrtModelAssets.modelFile(ctx, OrtModelAssets.MODEL_SEG);
        if (fSeg != null && fSeg.isFile()) {
            return fSeg.getAbsolutePath();
        }
        return null;
    }

    private static String selectStyleModel(int lux, int cct) {
        if (lux > 260 && cct < 4692) {
            return OrtModelAssets.MODEL_LOW;
        }
        return OrtModelAssets.MODEL_HIGH;
    }

    private static boolean runPipeline(
            Bitmap bmp, String stylePath, String colorPath, String segPath, String styleName, boolean rotCcw) {
        long tAll = System.currentTimeMillis();
        int origPri = Process.THREAD_PRIORITY_DEFAULT;
        try {
            origPri = Process.getThreadPriority(Process.myTid());
            Process.setThreadPriority(Process.THREAD_PRIORITY_MORE_FAVORABLE);
        } catch (Throwable ignored) {
        }
        Bitmap work = null;
        boolean rotated = false;
        boolean scaled = false;
        int origW = bmp.getWidth();
        int origH = bmp.getHeight();
        try {
            work = bmp;
            if (origH > origW) {
                work = rotate90(bmp, rotCcw);
                if (work == null) {
                    return false;
                }
                rotated = true;
            }
            int rw = work.getWidth();
            int rh = work.getHeight();
            Bitmap src4k = work;
            if (rw > W4K || rh > H4K) {
                src4k = scaleDownTo4K(work, rw, rh);
                if (src4k == null) {
                    return false;
                }
                scaled = true;
            }
            int w1 = src4k.getWidth();
            int h1 = src4k.getHeight();
            int padTop = (H4K - h1) / 2;
            int padLeft = (W4K - w1) / 2;

            byte[] big = new byte[W4K * H4K * 3];
            extractPaddedBig(src4k, w1, h1, padTop, padLeft, big);

            ByteBuffer sharedRaw = ByteBuffer.allocateDirect(BUF_SHARED_FLOATS * 4).order(ByteOrder.nativeOrder());
            FloatBuffer sharedFb = sharedRaw.asFloatBuffer();
            ByteBuffer maskRaw = ByteBuffer.allocateDirect(BUF_MASK_FLOATS * 4).order(ByteOrder.nativeOrder());
            FloatBuffer maskFb = maskRaw.asFloatBuffer();

            // Phase A: 4x4 Box Average -> selfie_seg mask -> 48px BORDER_REFLECT -> styletrans -> 1024x768 styled u8
            reportProgress(44, "styletrans");
            long tA = System.currentTimeMillis();
            String maskTag = fillStyleInputs(big, segPath, sAllowXnn, sharedFb, maskFb);
            byte[] styledSmall = runStyleSessionWithFallback(stylePath, sAllowXnn, sharedFb, maskFb);
            if (styledSmall == null) {
                return false;
            }
            long msA = System.currentTimeMillis() - tA;

            // Phase B: 48-tile colorfix_544x544 (row-buffered, sub-progress 50%..82%)
            reportProgress(50, "colorfix");
            long tB = System.currentTimeMillis();
            boolean okB = runColorfixWithFallback(colorPath, styledSmall, big, sharedFb);
            if (!okB) {
                return false;
            }
            long msB = System.currentTimeMillis() - tB;

            writeBackCrop(src4k, w1, h1, padTop, padLeft, big);
            if (scaled && src4k != work) {
                drawScaledBack(src4k, work);
                src4k.recycle();
            }
            if (rotated && work != bmp) {
                drawRotatedBack(work, bmp, rotCcw);
                work.recycle();
            }
            long msAll = System.currentTimeMillis() - tAll;
            logOrtOk(styleName, origW, origH, rotCcw, maskTag, sParWorkers, msA, msB, msAll);
            return true;
        } catch (Throwable t) {
            RuntimeLogger.e(TAG, "ORT_FAIL err=" + t.getClass().getSimpleName() + ": " + t.getMessage());
            return false;
        } finally {
            try {
                Process.setThreadPriority(origPri);
            } catch (Throwable ignored) {
            }
        }
    }

    // ---------------- 几何前/后处理（逐像素对齐三阶段几何前/后处理契约） ----------------

    private static Bitmap rotate90(Bitmap src, boolean ccw) {
        Matrix m = new Matrix();
        if (ccw) {
            m.setRotate(-90.0f);
        } else {
            m.setRotate(90.0f);
        }
        return Bitmap.createBitmap(src, 0, 0, src.getWidth(), src.getHeight(), m, false);
    }

    private static void drawRotatedBack(Bitmap src, Bitmap dst, boolean ccw) {
        Canvas c = new Canvas(dst);
        Matrix m = new Matrix();
        if (ccw) {
            m.setRotate(90.0f);
            m.postTranslate((float) dst.getWidth(), 0.0f);
        } else {
            m.setRotate(-90.0f);
            m.postTranslate(0.0f, (float) dst.getHeight());
        }
        c.drawBitmap(src, m, null);
    }

    private static Bitmap scaleDownTo4K(Bitmap src, int rw, int rh) {
        float sx = ((float) W4K) / ((float) rw);
        float sy = ((float) H4K) / ((float) rh);
        float s = sx;
        if (sy < s) {
            s = sy;
        }
        int nw = (int) (rw * s + 0.5f);
        int nh = (int) (rh * s + 0.5f);
        if (nw > W4K) {
            nw = W4K;
        }
        if (nh > H4K) {
            nh = H4K;
        }
        return Bitmap.createScaledBitmap(src, nw, nh, true);
    }

    private static void drawScaledBack(Bitmap src, Bitmap dst) {
        Canvas c = new Canvas(dst);
        android.graphics.Rect sr = new android.graphics.Rect(0, 0, src.getWidth(), src.getHeight());
        android.graphics.Rect dr = new android.graphics.Rect(0, 0, dst.getWidth(), dst.getHeight());
        c.drawBitmap(src, sr, dr, null);
    }

    /** BORDER_REFLECT_101: c b a | d c b a | g f e */
    static int reflect101(int i, int n) {
        if (n <= 1) {
            return 0;
        }
        while (i < 0 || i >= n) {
            if (i < 0) {
                i = -i;
            }
            if (i >= n) {
                i = 2 * n - 2 - i;
            }
        }
        return i;
    }

    /** BORDER_REFLECT: c b a | a b c ... | c b a */
    static int reflect100(int i, int n) {
        if (n <= 1) {
            return 0;
        }
        while (i < 0 || i >= n) {
            if (i < 0) {
                i = -i - 1;
            }
            if (i >= n) {
                i = 2 * n - 1 - i;
            }
        }
        return i;
    }

    private static void extractPaddedBig(
            Bitmap src, int w1, int h1, int padTop, int padLeft, byte[] big) {
        copyBitmapRows(src, w1, h1, padTop, padLeft, big);
        if (w1 != W4K || h1 != H4K) {
            fillReflect101Borders(w1, h1, padTop, padLeft, big);
        }
    }

    private static void copyBitmapRows(
            Bitmap src, int w1, int h1, int padTop, int padLeft, byte[] big) {
        int[] rowBuf = new int[w1];
        for (int y = 0; y < h1; y++) {
            src.getPixels(rowBuf, 0, w1, 0, y, w1, 1);
            int dstRow = (y + padTop) * W4K + padLeft;
            for (int x = 0; x < w1; x++) {
                int px = rowBuf[x];
                int di = (dstRow + x) * 3;
                big[di] = (byte) ((px >>> 16) & 0xFF);
                big[di + 1] = (byte) ((px >>> 8) & 0xFF);
                big[di + 2] = (byte) (px & 0xFF);
            }
        }
    }

    private static void fillReflect101Borders(int w1, int h1, int padTop, int padLeft, byte[] big) {
        // Horizontal borders on valid rows
        for (int y = 0; y < h1; y++) {
            int rowOff = (y + padTop) * W4K;
            for (int x = 0; x < padLeft; x++) {
                int sx = reflect101(x - padLeft, w1) + padLeft;
                copyRgb3(big, (rowOff + sx) * 3, (rowOff + x) * 3);
            }
            for (int x = padLeft + w1; x < W4K; x++) {
                int sx = reflect101(x - padLeft, w1) + padLeft;
                copyRgb3(big, (rowOff + sx) * 3, (rowOff + x) * 3);
            }
        }
        // Vertical borders (entire rows)
        int rowBytes = W4K * 3;
        for (int y = 0; y < padTop; y++) {
            int sy = reflect101(y - padTop, h1) + padTop;
            System.arraycopy(big, sy * rowBytes, big, y * rowBytes, rowBytes);
        }
        for (int y = padTop + h1; y < H4K; y++) {
            int sy = reflect101(y - padTop, h1) + padTop;
            System.arraycopy(big, sy * rowBytes, big, y * rowBytes, rowBytes);
        }
    }

    private static void copyRgb3(byte[] arr, int srcOff, int dstOff) {
        arr[dstOff] = arr[srcOff];
        arr[dstOff + 1] = arr[srcOff + 1];
        arr[dstOff + 2] = arr[srcOff + 2];
    }

    private static void writeBackCrop(
            Bitmap dst, int w1, int h1, int padTop, int padLeft, byte[] big) {
        int[] rowBuf = new int[w1];
        for (int y = 0; y < h1; y++) {
            int srcRow = (y + padTop) * W4K;
            for (int x = 0; x < w1; x++) {
                int si = (srcRow + x + padLeft) * 3;
                int r = big[si] & 0xFF;
                int g = big[si + 1] & 0xFF;
                int b = big[si + 2] & 0xFF;
                rowBuf[x] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
            dst.setPixels(rowBuf, 0, w1, 0, y, w1, 1);
        }
    }

    private static final int SEG_S = 256;

    /** 4x4 Box Average -> 1024x768 -> 48px BORDER_REFLECT -> NCHW float32 + selfie_seg mask (fail-safe zero mask) */
    private static String fillStyleInputs(byte[] big, String segPath, boolean allowXnn, FloatBuffer rgbFb, FloatBuffer maskFb) {
        byte[] small = new byte[NW * NH * 3];
        downsample4x4Box(big, small);
        fillStyleRgb(small, rgbFb);
        if (segPath != null && fillMaskFromSelfieSeg(segPath, allowXnn, small, maskFb)) {
            return "selfie";
        }
        fillMaskZero(maskFb);
        return "zero";
    }

    private static boolean fillMaskFromSelfieSeg(String segPath, boolean allowXnn, byte[] small, FloatBuffer maskFb) {
        try {
            ByteBuffer segRaw = ByteBuffer.allocateDirect(3 * SEG_S * SEG_S * 4).order(ByteOrder.nativeOrder());
            FloatBuffer segFb = segRaw.asFloatBuffer();
            fillSegInput256(small, segFb);
            float[] alphas = runSegSession(segPath, allowXnn, segFb);
            if (alphas == null || alphas.length < SEG_S * SEG_S) {
                return false;
            }
            fillMaskFromAlphas256(alphas, maskFb);
            return true;
        } catch (Throwable t) {
            RuntimeLogger.w(TAG, "selfie_seg fallback to zero mask: " + t.getClass().getSimpleName());
            return false;
        }
    }

    /** 1024x768 -> 256x256 exact 3x4 box average, normalized to [-1, 1] NCHW */
    private static void fillSegInput256(byte[] small, FloatBuffer segFb) {
        segFb.clear();
        int plane = SEG_S * SEG_S;
        for (int gy = 0; gy < SEG_S; gy++) {
            int y0 = gy * 3;
            int dRow = gy * SEG_S;
            for (int gx = 0; gx < SEG_S; gx++) {
                int x0 = gx << 2;
                int sr = 0;
                int sg = 0;
                int sb = 0;
                for (int dy = 0; dy < 3; dy++) {
                    int rowOff = (y0 + dy) * NW + x0;
                    for (int dx = 0; dx < 4; dx++) {
                        int si = (rowOff + dx) * 3;
                        sr = sr + (small[si] & 0xFF);
                        sg = sg + (small[si + 1] & 0xFF);
                        sb = sb + (small[si + 2] & 0xFF);
                    }
                }
                int di = dRow + gx;
                segFb.put(di, (((sr + 6) / 12) - 127.5f) * INV_127_5);
                segFb.put(plane + di, (((sg + 6) / 12) - 127.5f) * INV_127_5);
                segFb.put(plane * 2 + di, (((sb + 6) / 12) - 127.5f) * INV_127_5);
            }
        }
        segFb.position(0);
        segFb.limit(3 * plane);
    }

    private static float[] runSegSession(String segPath, boolean allowXnn, FloatBuffer segFb) {
        Object opts = null;
        Object sess = null;
        Object tIn = null;
        Object res = null;
        try {
            Class<?> cEnv = Class.forName("ai.onnxruntime.OrtEnvironment");
            Class<?> cOpts = Class.forName("ai.onnxruntime.OrtSession$SessionOptions");
            Class<?> cTensor = Class.forName("ai.onnxruntime.OnnxTensor");
            Object env = cEnv.getMethod("getEnvironment").invoke(null);
            opts = buildSessionOptions(cEnv, cOpts, calcWorkerThreads(), allowXnn);
            Method mCreate = cEnv.getMethod("createSession", String.class, cOpts);
            sess = mCreate.invoke(env, segPath, opts);

            Method mCreateTensor = cTensor.getMethod("createTensor", cEnv, FloatBuffer.class, long[].class);
            tIn = mCreateTensor.invoke(null, env, segFb, new long[] { 1L, 3L, SEG_S, SEG_S });
            Map<String, Object> inputs = Collections.singletonMap("pixel_values", tIn);

            Method mRun = sess.getClass().getMethod("run", Map.class);
            res = mRun.invoke(sess, inputs);
            FloatBuffer outFb = extractOutputFloatBuffer(res);
            if (outFb == null) {
                return null;
            }
            float[] alphas = new float[SEG_S * SEG_S];
            outFb.position(0);
            outFb.get(alphas);
            return alphas;
        } catch (Throwable t) {
            RuntimeLogger.w(TAG, "runSegSession err=" + t.getClass().getSimpleName());
            return null;
        } finally {
            closeQuietly(res);
            closeQuietly(tIn);
            closeQuietly(sess);
            closeQuietly(opts);
        }
    }

    /** Bilinear upsample 256x256 alphas [0,1] -> 768x1024 + 48px BORDER_REFLECT -> 864x1120 maskFb */
    private static void fillMaskFromAlphas256(float[] alphas, FloatBuffer maskFb) {
        maskFb.clear();
        for (int y = 0; y < PH; y++) {
            int sy = reflect100(y - PAD, NH);
            float fy = ((sy + 0.5f) * SEG_S) / NH - 0.5f;
            fillMaskAlphaRow(alphas, fy, y * PW, maskFb);
        }
        maskFb.position(0);
        maskFb.limit(BUF_MASK_FLOATS);
    }

    private static void logOrtOk(
            String styleName, int origW, int origH, boolean rotCcw, String maskTag,
            int parWorkers, long msA, long msB, long msAll) {
        String rotTag = "cw";
        if (rotCcw) {
            rotTag = "ccw";
        }
        RuntimeLogger.i(TAG, "ORT_OK model=" + styleName + " size=" + origW + "x" + origH
                + " rot=" + rotTag + " mask=" + maskTag
                + " ep=" + sLastEp + " thr=" + sLastThr + " par=" + parWorkers
                + " styleMs=" + msA + " colorfixMs=" + msB + " totalMs=" + msAll);
    }

    private static float fracSegCoord(float f) {
        if (f < 0.0f || f >= SEG_S - 1) {
            return 0.0f;
        }
        return f - (float) Math.floor(f);
    }

    private static void fillMaskAlphaRow(float[] alphas, float fy, int dRow, FloatBuffer maskFb) {
        int y0 = clampSegIdx((int) Math.floor(fy));
        int y1 = clampSegIdx(y0 + 1);
        float wy = fracSegCoord(fy);
        int row0 = y0 * SEG_S;
        int row1 = y1 * SEG_S;
        for (int x = 0; x < PW; x++) {
            int sx = reflect100(x - PAD, NW);
            float fx = ((sx + 0.5f) * SEG_S) / NW - 0.5f;
            float a = sampleAlphaBilinear(alphas, row0, row1, wy, fx);
            maskFb.put(dRow + x, encodeAlphaToMaskQ(a));
        }
    }

    private static float sampleAlphaBilinear(float[] alphas, int row0, int row1, float wy, float fx) {
        int x0 = clampSegIdx((int) Math.floor(fx));
        int x1 = clampSegIdx(x0 + 1);
        float wx = fracSegCoord(fx);
        float v00 = alphas[row0 + x0];
        float v01 = alphas[row0 + x1];
        float v10 = alphas[row1 + x0];
        float v11 = alphas[row1 + x1];
        float top = v00 + (v01 - v00) * wx;
        float bot = v10 + (v11 - v10) * wx;
        return top + (bot - top) * wy;
    }

    private static int clampSegIdx(int v) {
        if (v < 0) {
            return 0;
        }
        if (v >= SEG_S) {
            return SEG_S - 1;
        }
        return v;
    }

    private static float encodeAlphaToMaskQ(float a) {
        int u8 = Math.round(a * 255.0f);
        if (u8 < 0) {
            u8 = 0;
        } else if (u8 > 255) {
            u8 = 255;
        }
        return (u8 - 128.0f) * INV_127_5;
    }

    private static void fillStyleRgb(byte[] small, FloatBuffer rgbFb) {
        rgbFb.clear();
        int plane = PH * PW;
        for (int y = 0; y < PH; y++) {
            int sy = reflect100(y - PAD, NH);
            fillStyleRgbRow(small, sy * NW, y * PW, plane, rgbFb);
        }
        rgbFb.position(0);
        rgbFb.limit(BUF_SHARED_FLOATS);
    }

    private static void fillStyleRgbRow(byte[] small, int sRow, int dRow, int plane, FloatBuffer rgbFb) {
        for (int x = 0; x < PW; x++) {
            int sx = reflect100(x - PAD, NW);
            int si = (sRow + sx) * 3;
            int di = dRow + x;
            rgbFb.put(di, encU8(small[si]));
            rgbFb.put(plane + di, encU8(small[si + 1]));
            rgbFb.put(plane * 2 + di, encU8(small[si + 2]));
        }
    }

    private static float encU8(byte b) {
        return ((b & 0xFF) - 128.0f) * INV_127_5;
    }

    private static void fillMaskZero(FloatBuffer maskFb) {
        maskFb.clear();
        for (int i = 0; i < BUF_MASK_FLOATS; i++) {
            maskFb.put(i, ZERO_Q);
        }
        maskFb.position(0);
        maskFb.limit(BUF_MASK_FLOATS);
    }

    private static void downsample4x4Box(byte[] big, byte[] small) {
        for (int sy = 0; sy < NH; sy++) {
            int y0 = sy << 2;
            int sRow = sy * NW;
            for (int sx = 0; sx < NW; sx++) {
                int x0 = sx << 2;
                int sr = 0;
                int sg = 0;
                int sb = 0;
                for (int dy = 0; dy < 4; dy++) {
                    int rowOff = (y0 + dy) * W4K + x0;
                    for (int dx = 0; dx < 4; dx++) {
                        int bi = (rowOff + dx) * 3;
                        sr = sr + (big[bi] & 0xFF);
                        sg = sg + (big[bi + 1] & 0xFF);
                        sb = sb + (big[bi + 2] & 0xFF);
                    }
                }
                int di = (sRow + sx) * 3;
                small[di] = (byte) ((sr + 8) >>> 4);
                small[di + 1] = (byte) ((sg + 8) >>> 4);
                small[di + 2] = (byte) ((sb + 8) >>> 4);
            }
        }
    }

    private static byte clampDec(float y) {
        int v = Math.round(y * 127.5f + 128.0f);
        if (v < 0) {
            v = 0;
        } else if (v > 255) {
            v = 255;
        }
        return (byte) v;
    }

    // ---------------- ORT 反射会话与串行推理 ----------------

    private static int calcWorkerThreads() {
        int cores = Runtime.getRuntime().availableProcessors();
        int n = cores - 1;
        if (n < 2) {
            n = 2;
        }
        if (n > 4) {
            n = 4;
        }
        return n;
    }

    private static int calcTileIntraThreads(int parWorkers) {
        int total = calcWorkerThreads();
        if (parWorkers <= 1) {
            return total;
        }
        int per = total / parWorkers;
        if (per < 2) {
            per = 2;
        }
        return per;
    }

    private static Object buildSessionOptions(
            Class<?> cEnv, Class<?> cOpts, int nThreads, boolean allowXnn) throws Exception {
        return buildSessionOptionsFull(cEnv, cOpts, nThreads, sAllowNnapi && !sNnapiBroken, allowXnn);
    }

    private static Object buildSessionOptionsFull(
            Class<?> cEnv, Class<?> cOpts, int nThreads, boolean allowNnapi, boolean allowXnn) throws Exception {
        Object opts = cOpts.getConstructor().newInstance();
        try {
            Method addCfg = cOpts.getMethod("addConfigEntry", String.class, String.class);
            addCfg.invoke(opts, "session.intra_op.allow_spinning", "0");
            addCfg.invoke(opts, "session.inter_op.allow_spinning", "0");
        } catch (Throwable ignored) {
        }
        String provStr = queryProvidersOnce(cEnv);
        boolean nnapiOk = false;
        if (allowNnapi && provStr.contains("NNAPI")) {
            nnapiOk = tryEnableNnapi(cOpts, opts);
        }
        boolean xnnOk = false;
        if (allowXnn && provStr.contains("XNNPACK")) {
            xnnOk = tryEnableXnnpackDirect(cOpts, opts, nThreads);
        }
        // ORT + XNNPACK 官方要求：启用 XNNPACK 时 CPU intra=1 且 allow_spinning=0，防止两套线程池抢核
        if (xnnOk) {
            applyCpuThreads(cOpts, opts, 1);
        } else {
            applyCpuThreads(cOpts, opts, nThreads);
        }
        sLastEp = formatEpTag(nnapiOk, xnnOk);
        sLastThr = nThreads;
        return opts;
    }

    private static String queryProvidersOnce(Class<?> cEnv) {
        try {
            Object provsObj = cEnv.getMethod("getAvailableProviders").invoke(null);
            String s = String.valueOf(provsObj);
            if (!sProvidersLogged) {
                sProvidersLogged = true;
                RuntimeLogger.i(TAG, "ORT_PROVIDERS=" + s);
            }
            return s;
        } catch (Throwable t) {
            return "";
        }
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    private static boolean tryEnableNnapi(Class<?> cOpts, Object opts) {
        try {
            Class cFlags = Class.forName("ai.onnxruntime.providers.NNAPIFlags");
            Enum fFp16 = Enum.valueOf(cFlags, "USE_FP16");
            Enum fNoCpu = Enum.valueOf(cFlags, "CPU_DISABLED");
            EnumSet flagSet = EnumSet.of(fFp16, fNoCpu);
            Method addNnapi = cOpts.getMethod("addNnapi", EnumSet.class);
            addNnapi.invoke(opts, flagSet);
            return true;
        } catch (Throwable t) {
            RuntimeLogger.w(TAG, "NNAPI enable skip: " + t.getClass().getSimpleName());
            return false;
        }
    }

    private static boolean tryEnableXnnpackDirect(Class<?> cOpts, Object opts, int nThreads) {
        try {
            Method addXnn = cOpts.getMethod("addXnnpack", Map.class);
            Map<String, String> xnnOpts = Collections.singletonMap("intra_op_num_threads", String.valueOf(nThreads));
            addXnn.invoke(opts, xnnOpts);
            return true;
        } catch (Throwable ignored) {
            return false;
        }
    }

    private static String formatEpTag(boolean nnapiOk, boolean xnnOk) {
        if (nnapiOk && xnnOk) {
            return "nnapi+xnn";
        }
        if (nnapiOk) {
            return "nnapi";
        }
        if (xnnOk) {
            return "xnn";
        }
        return "cpu";
    }

    private static boolean tryEnableXnnpack(Class<?> cEnv, Class<?> cOpts, Object opts, int nThreads) {
        try {
            Object provsObj = cEnv.getMethod("getAvailableProviders").invoke(null);
            if (!(provsObj instanceof Set)) {
                return false;
            }
            if (!containsXnnpack((Set<?>) provsObj)) {
                return false;
            }
            Method addXnn = cOpts.getMethod("addXnnpack", Map.class);
            Map<String, String> xnnOpts = Collections.singletonMap("intra_op_num_threads", String.valueOf(nThreads));
            addXnn.invoke(opts, xnnOpts);
            return true;
        } catch (Throwable ignored) {
            return false;
        }
    }

    private static boolean containsXnnpack(Set<?> provs) {
        String s = String.valueOf(provs);
        return s.contains("XNNPACK");
    }

    private static void applyCpuThreads(Class<?> cOpts, Object opts, int nThreads) {
        try {
            Method mIntra = cOpts.getMethod("setIntraOpNumThreads", int.class);
            mIntra.invoke(opts, Integer.valueOf(nThreads));
        } catch (Throwable ignored) {
        }
        try {
            Method mInter = cOpts.getMethod("setInterOpNumThreads", int.class);
            mInter.invoke(opts, Integer.valueOf(1));
        } catch (Throwable ignored) {
        }
    }

    private static byte[] runStyleSessionWithFallback(
            String modelPath, boolean allowXnn, FloatBuffer rgbFb, FloatBuffer maskFb) {
        byte[] out = runStyleSession(modelPath, allowXnn, rgbFb, maskFb);
        if (out != null) {
            return out;
        }
        if (sAllowNnapi && !sNnapiBroken) {
            RuntimeLogger.w(TAG, "NNAPI styletrans failed -> trip circuit breaker & retry XNNPACK/CPU");
            sNnapiBroken = true;
            return runStyleSession(modelPath, allowXnn, rgbFb, maskFb);
        }
        return null;
    }

    private static boolean runColorfixWithFallback(
            String modelPath, byte[] styledSmall, byte[] big, FloatBuffer sharedFb) {
        if (runColorfixSession(modelPath, styledSmall, big, sharedFb)) {
            return true;
        }
        if (sAllowNnapi && !sNnapiBroken) {
            RuntimeLogger.w(TAG, "NNAPI colorfix failed -> trip circuit breaker & retry XNNPACK/CPU");
            sNnapiBroken = true;
            return runColorfixSession(modelPath, styledSmall, big, sharedFb);
        }
        return false;
    }

    static boolean isOutputSane(FloatBuffer fb, int expectedLen) {
        if (fb == null || fb.limit() < expectedLen) {
            return false;
        }
        int step = expectedLen / 64;
        if (step < 1) {
            step = 1;
        }
        int nonZeroCount = 0;
        for (int i = 0; i < expectedLen; i += step) {
            int st = checkSampleAt(fb, i);
            if (st < 0) {
                return false;
            }
            nonZeroCount = nonZeroCount + st;
        }
        return nonZeroCount > 0;
    }

    private static int checkSampleAt(FloatBuffer fb, int idx) {
        float v = fb.get(idx);
        if (Float.isNaN(v) || Float.isInfinite(v)) {
            return -1;
        }
        if (v > -0.99f || v < -1.02f) {
            return 1;
        }
        return 0;
    }

    private static byte[] runStyleSession(String modelPath, boolean allowXnn, FloatBuffer rgbFb, FloatBuffer maskFb) {
        Object session = null;
        Object tRgb = null;
        Object tMask = null;
        Object res = null;
        try {
            Class<?> cEnv = Class.forName("ai.onnxruntime.OrtEnvironment");
            Class<?> cOpts = Class.forName("ai.onnxruntime.OrtSession$SessionOptions");
            Class<?> cSess = Class.forName("ai.onnxruntime.OrtSession");
            Class<?> cTensor = Class.forName("ai.onnxruntime.OnnxTensor");

            Object env = cEnv.getMethod("getEnvironment").invoke(null);
            Object opts = buildSessionOptions(cEnv, cOpts, calcWorkerThreads(), allowXnn);
            session = cEnv.getMethod("createSession", String.class, cOpts).invoke(env, modelPath, opts);

            Method mk = cTensor.getMethod("createTensor", cEnv, FloatBuffer.class, long[].class);
            tRgb = mk.invoke(null, env, rgbFb, new long[] { 1L, 3L, (long) PH, (long) PW });
            tMask = mk.invoke(null, env, maskFb, new long[] { 1L, 1L, (long) PH, (long) PW });

            Map<String, Object> feed = new HashMap<String, Object>();
            feed.put("rgb", tRgb);
            feed.put("mask", tMask);

            res = cSess.getMethod("run", Map.class).invoke(session, feed);
            FloatBuffer outFb = extractOutputFloatBuffer(res);
            if (!isOutputSane(outFb, BUF_SHARED_FLOATS)) {
                RuntimeLogger.w(TAG, "styletrans output sanity check failed");
                return null;
            }
            return cropStyled1024x768(outFb);
        } catch (Throwable t) {
            RuntimeLogger.e(TAG, "runStyleSession fail: " + t.getClass().getSimpleName());
            return null;
        } finally {
            closeQuietly(res);
            closeQuietly(tRgb);
            closeQuietly(tMask);
            closeQuietly(session);
        }
    }

    private static void putDecRgb3(FloatBuffer outFb, int si, int plane, byte[] dst, int di) {
        dst[di] = clampDec(outFb.get(si));
        dst[di + 1] = clampDec(outFb.get(plane + si));
        dst[di + 2] = clampDec(outFb.get(plane * 2 + si));
    }

    private static byte[] cropStyled1024x768(FloatBuffer outFb) {
        byte[] styled = new byte[NW * NH * 3];
        int plane = PH * PW;
        for (int y = 0; y < NH; y++) {
            int sRow = (y + PAD) * PW + PAD;
            int dRow = y * NW;
            for (int x = 0; x < NW; x++) {
                putDecRgb3(outFb, sRow + x, plane, styled, (dRow + x) * 3);
            }
        }
        return styled;
    }

    private static boolean runColorfixSession(
            String modelPath, byte[] styledSmall, byte[] big, FloatBuffer sharedFb) {
        boolean allowXnn = sAllowXnn;
        int parWorkers = sParWorkers;
        Object session = null;
        try {
            Class<?> cEnv = Class.forName("ai.onnxruntime.OrtEnvironment");
            Class<?> cOpts = Class.forName("ai.onnxruntime.OrtSession$SessionOptions");
            Class<?> cSess = Class.forName("ai.onnxruntime.OrtSession");
            Class<?> cTensor = Class.forName("ai.onnxruntime.OnnxTensor");

            Object env = cEnv.getMethod("getEnvironment").invoke(null);
            int intra = calcTileIntraThreads(parWorkers);
            Object opts = buildSessionOptions(cEnv, cOpts, intra, allowXnn);
            session = cEnv.getMethod("createSession", String.class, cOpts).invoke(env, modelPath, opts);

            Method mk = cTensor.getMethod("createTensor", cEnv, FloatBuffer.class, long[].class);
            Method run = cSess.getMethod("run", Map.class);
            long[] shape = new long[] { 1L, 6L, (long) TILE, (long) TILE };

            // 行双缓冲：top16(192KiB) 保存上一行纯净原始底边，rowOut(6MiB) 保存当前行 8 tile 输出
            // 彻底根除原地覆写 big 导致相邻 tile 左/上 16px margin 被污染的 1px 接缝
            byte[] top16 = new byte[MARGIN * W4K * 3];
            byte[] rowOut = new byte[STEP * W4K * 3];
            int numCols = W4K / STEP;
            int totalTiles = (H4K / STEP) * numCols;
            sTileDone.set(0);
            sTileTotal = totalTiles;

            for (int ty = 0; ty < H4K; ty += STEP) {
                boolean rowOk = runColorfixRow(
                        env, session, mk, run, shape, styledSmall, big, top16, rowOut,
                        sharedFb, ty, numCols, parWorkers);
                if (!rowOk) {
                    return false;
                }
                commitColorfixRow(big, top16, rowOut, ty);
            }
            return true;
        } catch (Throwable t) {
            RuntimeLogger.e(TAG, "runColorfixSession fail: " + t.getClass().getSimpleName());
            return false;
        } finally {
            closeQuietly(session);
        }
    }

    private static boolean runColorfixRow(
            Object env, Object session, Method mk, Method run, long[] shape,
            byte[] styledSmall, byte[] big, byte[] top16, byte[] rowOut,
            FloatBuffer sharedFb, int ty, int numCols, int parWorkers) {
        AtomicInteger nextCol = new AtomicInteger(0);
        AtomicBoolean failed = new AtomicBoolean(false);
        Thread helperThread = null;
        if (parWorkers >= 2) {
            StyleOrtTileWorker w2 = new StyleOrtTileWorker(
                    env, session, mk, run, shape, styledSmall, big, top16, rowOut,
                    ty, numCols, nextCol, failed, null);
            helperThread = new Thread(w2, "OrtColorfixW2");
            helperThread.start();
        }
        StyleOrtTileWorker w1 = new StyleOrtTileWorker(
                env, session, mk, run, shape, styledSmall, big, top16, rowOut,
                ty, numCols, nextCol, failed, sharedFb);
        w1.run();
        if (helperThread != null) {
            try {
                helperThread.join();
            } catch (InterruptedException ie) {
                Thread.currentThread().interrupt();
                return false;
            }
        }
        return !failed.get();
    }

    private static void commitColorfixRow(byte[] big, byte[] top16, byte[] rowOut, int ty) {
        int h = H4K - ty;
        if (h > STEP) {
            h = STEP;
        }
        int rowStride = W4K * 3;
        if (h >= MARGIN) {
            int srcOff = (ty + h - MARGIN) * rowStride;
            System.arraycopy(big, srcOff, top16, 0, MARGIN * rowStride);
        }
        System.arraycopy(rowOut, 0, big, ty * rowStride, h * rowStride);
    }

    static void fillColorfixTileClean(
            byte[] styledSmall, byte[] big, byte[] top16, FloatBuffer fb, int ty, int tx) {
        float[] tmp = new float[BUF_X6_FLOATS];
        int plane = TILE * TILE;
        int yStart = ty - MARGIN;
        int xStart = tx - MARGIN;
        for (int dy = 0; dy < TILE; dy++) {
            int gy = yStart + dy;
            int dRow = dy * TILE;
            if (gy < 0 || gy >= H4K) {
                fillTileRowZeroArr(tmp, dRow, plane);
                continue;
            }
            int syRow = (gy >>> 2) * NW;
            if (gy < ty) {
                int topRow = (gy - (ty - MARGIN)) * W4K;
                fillTileRowArr(styledSmall, syRow, top16, topRow, xStart, dRow, plane, tmp);
            } else {
                int bgRow = gy * W4K;
                fillTileRowArr(styledSmall, syRow, big, bgRow, xStart, dRow, plane, tmp);
            }
        }
        fb.clear();
        fb.put(tmp, 0, BUF_X6_FLOATS);
        fb.position(0);
        fb.limit(BUF_X6_FLOATS);
    }

    private static void fillTileRowArr(
            byte[] styledSmall, int syRow, byte[] origSrc, int origRow,
            int xStart, int dRow, int plane, float[] tmp) {
        float[] lut = ENC_LUT;
        int p1 = plane;
        int p2 = plane * 2;
        int p3 = plane * 3;
        int p4 = plane * 4;
        int p5 = plane * 5;
        for (int dx = 0; dx < TILE; dx++) {
            int gx = xStart + dx;
            int di = dRow + dx;
            if (gx < 0 || gx >= W4K) {
                tmp[di] = ZERO_Q;
                tmp[p1 + di] = ZERO_Q;
                tmp[p2 + di] = ZERO_Q;
                tmp[p3 + di] = ZERO_Q;
                tmp[p4 + di] = ZERO_Q;
                tmp[p5 + di] = ZERO_Q;
            } else {
                int si = (syRow + (gx >>> 2)) * 3;
                int bi = (origRow + gx) * 3;
                tmp[di] = lut[styledSmall[si] & 0xFF];
                tmp[p1 + di] = lut[styledSmall[si + 1] & 0xFF];
                tmp[p2 + di] = lut[styledSmall[si + 2] & 0xFF];
                tmp[p3 + di] = lut[origSrc[bi] & 0xFF];
                tmp[p4 + di] = lut[origSrc[bi + 1] & 0xFF];
                tmp[p5 + di] = lut[origSrc[bi + 2] & 0xFF];
            }
        }
    }

    private static void fillTileRowZeroArr(float[] tmp, int dRow, int plane) {
        int p1 = plane;
        int p2 = plane * 2;
        int p3 = plane * 3;
        int p4 = plane * 4;
        int p5 = plane * 5;
        for (int dx = 0; dx < TILE; dx++) {
            int di = dRow + dx;
            tmp[di] = ZERO_Q;
            tmp[p1 + di] = ZERO_Q;
            tmp[p2 + di] = ZERO_Q;
            tmp[p3 + di] = ZERO_Q;
            tmp[p4 + di] = ZERO_Q;
            tmp[p5 + di] = ZERO_Q;
        }
    }

    static void writeTileCenterToRow(FloatBuffer outFb, byte[] rowOut, int ty, int tx) {
        int totalOut = 3 * TILE * TILE;
        float[] tmp = new float[totalOut];
        outFb.position(0);
        outFb.get(tmp, 0, totalOut);
        copyTileFloatToRow(tmp, rowOut, ty, tx);
    }

    private static void copyTileFloatToRow(float[] tmp, byte[] rowOut, int ty, int tx) {
        int plane = TILE * TILE;
        int h = H4K - ty;
        if (h > STEP) {
            h = STEP;
        }
        int w = W4K - tx;
        if (w > STEP) {
            w = STEP;
        }
        int p2 = plane * 2;
        for (int dy = 0; dy < h; dy++) {
            int sRow = (dy + MARGIN) * TILE + MARGIN;
            int dRow = dy * W4K + tx;
            for (int dx = 0; dx < w; dx++) {
                int si = sRow + dx;
                int di = (dRow + dx) * 3;
                rowOut[di] = clampDec(tmp[si]);
                rowOut[di + 1] = clampDec(tmp[plane + si]);
                rowOut[di + 2] = clampDec(tmp[p2 + si]);
            }
        }
    }

    static FloatBuffer extractOutputFloatBuffer(Object result) {
        try {
            Object onnxVal = Class.forName("ai.onnxruntime.OrtSession$Result")
                    .getMethod("get", int.class).invoke(result, Integer.valueOf(0));
            if (onnxVal == null) {
                return null;
            }
            Object fbObj = onnxVal.getClass().getMethod("getFloatBuffer").invoke(onnxVal);
            if (fbObj instanceof FloatBuffer) {
                return (FloatBuffer) fbObj;
            }
        } catch (Throwable t) {
            RuntimeLogger.e(TAG, "extractOutputFloatBuffer fail: " + t.getClass().getSimpleName());
        }
        return null;
    }

    static void closeQuietly(Object o) {
        if (o == null) {
            return;
        }
        try {
            o.getClass().getMethod("close").invoke(o);
        } catch (Throwable ignored) {
        }
    }
}
