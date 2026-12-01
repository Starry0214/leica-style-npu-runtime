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
import android.content.res.AssetManager;
import android.os.StatFs;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.security.MessageDigest;

import io.leicart.style.RuntimeLogger;

/**
 * On-demand atomic ONNX model extractor with optional size/SHA-256 verification.
 *
 * <p>Designed so that accelerator-capable devices incur zero disk extraction and zero cold-start
 * overhead; extraction only runs when the universal ORT fallback path is actually invoked.</p>
 *
 * <p>Host applications may either:
 * <ul>
 *   <li>Point {@link #setExternalModelDir(File)} to an on-device directory containing the ONNX files, or</li>
 *   <li>Configure {@link #configureAssetSpecs(String, ModelSpec[])} to extract bundled assets on demand.</li>
 * </ul></p>
 */
public final class OrtModelAssets {

    private static final String TAG = "OrtModelAssets";
    private static final String READY_SENTINEL = "ORT_STYLE_ASSETS_V1";
    private static final long MIN_FREE_BYTES = 120L << 20; // 120 MiB

    public static final String MODEL_LOW = "styletrans_low_864x1120.onnx";
    public static final String MODEL_HIGH = "styletrans_high_864x1120.onnx";
    public static final String MODEL_COLORFIX = "colorfix_544x544.onnx";
    public static final String MODEL_SEG = "selfie_seg.onnx";

    /**
     * Integrity descriptor for a bundled ONNX model asset.
     * Set {@code expectedSize <= 0} or {@code expectedSha256 == null} to skip strict verification
     * (useful when testing with synthetic dummy models).
     */
    public static final class ModelSpec {
        public final String fileName;
        public final long expectedSize;
        public final String expectedSha256;
        public final boolean optional;

        public ModelSpec(String fileName, long expectedSize, String expectedSha256, boolean optional) {
            this.fileName = fileName;
            this.expectedSize = expectedSize;
            this.expectedSha256 = expectedSha256;
            this.optional = optional;
        }
    }

    private static volatile File sExternalModelDir = null;
    private static volatile String sAssetPrefix = "ort_models/";
    private static volatile ModelSpec[] sSpecs = new ModelSpec[] {
        new ModelSpec(MODEL_LOW, -1L, null, false),
        new ModelSpec(MODEL_HIGH, -1L, null, false),
        new ModelSpec(MODEL_COLORFIX, -1L, null, false),
        new ModelSpec(MODEL_SEG, -1L, null, true)
    };
    private static volatile boolean sVerified = false;

    private OrtModelAssets() {
    }

    /**
     * Points the runtime directly at an external directory holding the ONNX files
     * (skips APK asset extraction).
     */
    public static void setExternalModelDir(File dir) {
        sExternalModelDir = dir;
        sVerified = false;
    }

    /**
     * Configures the APK asset prefix and expected model specs (size/SHA-256).
     */
    public static void configureAssetSpecs(String assetPrefix, ModelSpec[] specs) {
        if (assetPrefix != null) {
            sAssetPrefix = assetPrefix.endsWith("/") ? assetPrefix : (assetPrefix + "/");
        }
        if (specs != null && specs.length > 0) {
            sSpecs = specs;
        }
        sVerified = false;
    }

    public static File modelFile(Context ctx, String name) {
        if (name == null) {
            return null;
        }
        File ext = sExternalModelDir;
        if (ext != null) {
            return new File(ext, name);
        }
        if (ctx == null) {
            return null;
        }
        File dir = new File(ctx.getFilesDir(), "ort_models");
        return new File(dir, name);
    }

    public static boolean ensureReady(Context ctx) {
        File ext = sExternalModelDir;
        if (ext != null) {
            return checkExternalDir(ext);
        }
        if (ctx == null) {
            return false;
        }
        if (sVerified && quickCheck(ctx)) {
            return true;
        }
        synchronized (OrtModelAssets.class) {
            if (quickCheck(ctx)) {
                sVerified = true;
                return true;
            }
            boolean ok = extractAll(ctx);
            if (ok) {
                sVerified = true;
            }
            return ok;
        }
    }

    private static boolean checkExternalDir(File dir) {
        ModelSpec[] specs = sSpecs;
        for (int i = 0; i < specs.length; i++) {
            ModelSpec sp = specs[i];
            if (sp.optional) {
                continue;
            }
            File f = new File(dir, sp.fileName);
            if (!f.isFile() || f.length() <= 0L) {
                RuntimeLogger.e(TAG, "missing required model in external dir: " + f.getAbsolutePath());
                return false;
            }
        }
        return true;
    }

    private static boolean quickCheck(Context ctx) {
        File dir = new File(ctx.getFilesDir(), "ort_models");
        File ready = new File(dir, ".ready");
        if (!ready.isFile()) {
            return false;
        }
        ModelSpec[] specs = sSpecs;
        for (int i = 0; i < specs.length; i++) {
            ModelSpec sp = specs[i];
            if (sp.optional) {
                continue;
            }
            File f = new File(dir, sp.fileName);
            if (!f.isFile()) {
                return false;
            }
            if (sp.expectedSize > 0L && f.length() != sp.expectedSize) {
                return false;
            }
        }
        return true;
    }

    private static boolean extractAll(Context ctx) {
        File filesDir = ctx.getFilesDir();
        if (!hasEnoughSpace(filesDir)) {
            RuntimeLogger.e(TAG, "ORT_ASSET_NO_SPACE need>=120MB");
            return false;
        }
        File dir = new File(filesDir, "ort_models");
        if (!dir.exists()) {
            dir.mkdirs();
        }
        File ready = new File(dir, ".ready");
        if (ready.exists()) {
            ready.delete();
        }
        AssetManager am = ctx.getAssets();
        ModelSpec[] specs = sSpecs;
        for (int i = 0; i < specs.length; i++) {
            ModelSpec sp = specs[i];
            boolean ok = extractOne(am, dir, sp);
            if (!ok && !sp.optional) {
                return false;
            }
        }
        return writeSentinel(ready);
    }

    private static boolean hasEnoughSpace(File dir) {
        try {
            StatFs sf = new StatFs(dir.getAbsolutePath());
            return sf.getAvailableBytes() >= MIN_FREE_BYTES;
        } catch (Throwable ignored) {
            return true;
        }
    }

    private static boolean extractOne(AssetManager am, File dir, ModelSpec sp) {
        File target = new File(dir, sp.fileName);
        if (target.isFile() && (sp.expectedSize <= 0L || target.length() == sp.expectedSize)) {
            return true;
        }
        File tmp = new File(dir, sp.fileName + ".tmp");
        if (tmp.exists()) {
            tmp.delete();
        }
        InputStream in = null;
        FileOutputStream out = null;
        try {
            in = am.open(sAssetPrefix + sp.fileName);
            out = new FileOutputStream(tmp);
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            long total = copyAndHash(in, out, md);
            out.flush();
            closeOut(out);
            out = null;
            closeIn(in);
            in = null;
            return finalizeExtracted(sp, tmp, target, total, toHex(md.digest()));
        } catch (Throwable t) {
            if (!sp.optional) {
                RuntimeLogger.e(TAG, "extract failed " + sp.fileName + " err=" + t.getClass().getSimpleName());
            }
            tmp.delete();
            return false;
        } finally {
            closeOut(out);
            closeIn(in);
        }
    }

    private static long copyAndHash(InputStream in, FileOutputStream out, MessageDigest md) throws Exception {
        byte[] buf = new byte[65536];
        long total = 0L;
        while (true) {
            int n = in.read(buf);
            if (n <= 0) {
                break;
            }
            out.write(buf, 0, n);
            md.update(buf, 0, n);
            total += (long) n;
        }
        return total;
    }

    private static boolean finalizeExtracted(ModelSpec sp, File tmp, File target, long total, String sha) {
        if (sp.expectedSize > 0L && total != sp.expectedSize) {
            RuntimeLogger.e(TAG, "size mismatch " + sp.fileName + " got=" + total + " exp=" + sp.expectedSize);
            tmp.delete();
            return false;
        }
        if (sp.expectedSha256 != null && !sp.expectedSha256.equalsIgnoreCase(sha)) {
            RuntimeLogger.e(TAG, "sha256 mismatch " + sp.fileName + " got=" + sha);
            tmp.delete();
            return false;
        }
        if (target.exists()) {
            target.delete();
        }
        if (!tmp.renameTo(target)) {
            RuntimeLogger.e(TAG, "rename failed " + sp.fileName);
            tmp.delete();
            return false;
        }
        RuntimeLogger.i(TAG, "extracted " + sp.fileName + " bytes=" + total);
        return true;
    }

    private static boolean writeSentinel(File ready) {
        FileOutputStream out = null;
        try {
            out = new FileOutputStream(ready);
            out.write(READY_SENTINEL.getBytes("UTF-8"));
            out.flush();
            return true;
        } catch (Throwable ignored) {
            return false;
        } finally {
            closeOut(out);
        }
    }

    private static String toHex(byte[] digest) {
        char[] hex = "0123456789abcdef".toCharArray();
        char[] out = new char[digest.length * 2];
        for (int i = 0; i < digest.length; i++) {
            int v = digest[i] & 0xFF;
            out[i * 2] = hex[v >>> 4];
            out[i * 2 + 1] = hex[v & 0x0F];
        }
        return new String(out);
    }

    private static void closeIn(InputStream in) {
        if (in != null) {
            try {
                in.close();
            } catch (Throwable ignored) {
            }
        }
    }

    private static void closeOut(FileOutputStream out) {
        if (out != null) {
            try {
                out.close();
            } catch (Throwable ignored) {
            }
        }
    }
}
