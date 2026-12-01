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
package io.leicart.style;

import android.content.Context;
import android.graphics.Bitmap;

import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;

import io.leicart.style.ort.StyleOrtBackend;

/**
 * Multi-backend style-transfer router with automatic circuit-breaking fallback.
 *
 * <p>Execution order:
 * <ol>
 *   <li>If CPU fallback is forced via debug flags or circuit breaker, go directly to {@link StyleOrtBackend}.</li>
 *   <li>Otherwise iterate registered accelerator backends ({@link #registerAccelerator(StyleBackend)}).</li>
 *   <li>If an accelerator declares a native canvas limit (e.g. 4096x3072) and the input exceeds it,
 *       automatically downscale an even-aligned copy for NPU execution and apply the bilinearly
 *       upsampled RGB color residual back onto the full-resolution bitmap (preserving 100% native sharpness).</li>
 *   <li>If all accelerators fail or none are available, trip the circuit breaker and fall back to ORT CPU/XNNPACK.</li>
 * </ol></p>
 */
public final class StyleBackendRouter {

    private static final String TAG = "StyleBackendRouter";

    private static final List<StyleBackend> ACCELERATORS = new CopyOnWriteArrayList<StyleBackend>();
    private static volatile StyleBackend sFallbackBackend = new StyleOrtBackend();

    private StyleBackendRouter() {
    }

    /**
     * Registers an NPU/GPU accelerator backend. Backends are tried in registration order.
     */
    public static void registerAccelerator(StyleBackend backend) {
        if (backend != null) {
            ACCELERATORS.add(backend);
        }
    }

    public static void clearAccelerators() {
        ACCELERATORS.clear();
    }

    /**
     * Overrides the default universal CPU fallback backend (defaults to {@link StyleOrtBackend}).
     */
    public static void setFallbackBackend(StyleBackend fallback) {
        if (fallback != null) {
            sFallbackBackend = fallback;
        }
    }

    public static boolean apply(Context ctx, Bitmap bmp, StyleRequest req) {
        if (bmp == null || req == null) {
            return false;
        }
        if (HardwareCaps.isForceCpu(ctx) || HardwareCaps.isTripped()) {
            return runFallback(ctx, bmp, req, "direct_cpu");
        }

        for (int i = 0; i < ACCELERATORS.size(); i++) {
            StyleBackend acc = ACCELERATORS.get(i);
            if (!acc.isAvailable(ctx)) {
                continue;
            }
            long t0 = System.currentTimeMillis();
            boolean ok = runGuarded(ctx, acc, bmp, req);
            if (ok) {
                long ms = System.currentTimeMillis() - t0;
                RuntimeLogger.i(TAG, "accelerator ok backend=" + acc.name() + " ms=" + ms);
                if (req.progress != null) {
                    req.progress.onComplete(acc.name(), ms);
                }
                return true;
            }
            RuntimeLogger.w(TAG, "accelerator failed backend=" + acc.name() + " -> trying next");
        }

        if (!ACCELERATORS.isEmpty()) {
            HardwareCaps.tripNpuFallback("all_accelerators_failed");
        }
        return runFallback(ctx, bmp, req, "fallback_cpu");
    }

    private static boolean runFallback(Context ctx, Bitmap bmp, StyleRequest req, String reason) {
        StyleBackend fb = sFallbackBackend;
        RuntimeLogger.i(TAG, "dispatch route=" + reason + " backend=" + fb.name()
                + " lux=" + req.lux + " cct=" + req.cct);
        long t0 = System.currentTimeMillis();
        boolean ok = fb.apply(ctx, bmp, req);
        if (ok && req.progress != null) {
            req.progress.onComplete(fb.name(), System.currentTimeMillis() - t0);
        }
        return ok;
    }

    private static boolean runGuarded(Context ctx, StyleBackend backend, Bitmap bmp, StyleRequest req) {
        int maxLong = backend.maxNativeLongSide();
        int maxShort = backend.maxNativeShortSide();
        if (maxLong <= 0 || maxShort <= 0) {
            return backend.apply(ctx, bmp, req);
        }
        int w = bmp.getWidth();
        int h = bmp.getHeight();
        int longSide = (w >= h) ? w : h;
        int shortSide = (w >= h) ? h : w;
        if (longSide <= maxLong && shortSide <= maxShort) {
            return backend.apply(ctx, bmp, req);
        }
        return runScaledResidual(ctx, backend, bmp, w, h, maxLong, maxShort, req);
    }

    private static boolean runScaledResidual(
            Context ctx, StyleBackend backend, Bitmap bmp,
            int w, int h, int maxLong, int maxShort, StyleRequest req) {
        int maxW = (w >= h) ? maxLong : maxShort;
        int maxH = (w >= h) ? maxShort : maxLong;
        float sx = ((float) maxW) / ((float) w);
        float sy = ((float) maxH) / ((float) h);
        float s = (sx < sy) ? sx : sy;
        int sw = ((int) (w * s)) & ~1;
        int sh = ((int) (h * s)) & ~1;
        if (sw < 64) {
            sw = 64;
        }
        if (sh < 64) {
            sh = 64;
        }
        if (sw > maxW) {
            sw = maxW;
        }
        if (sh > maxH) {
            sh = maxH;
        }
        Bitmap origSmall = null;
        Bitmap styledSmall = null;
        try {
            origSmall = Bitmap.createScaledBitmap(bmp, sw, sh, true);
            if (origSmall == null) {
                return false;
            }
            styledSmall = origSmall.copy(Bitmap.Config.ARGB_8888, true);
            if (styledSmall == null) {
                return false;
            }
            if (!backend.apply(ctx, styledSmall, req)) {
                return false;
            }
            applyBilinearResidual(bmp, origSmall, styledSmall, w, h, sw, sh);
            RuntimeLogger.i(TAG, "scaled_residual backend=" + backend.name()
                    + " " + w + "x" + h + " via=" + sw + "x" + sh);
            return true;
        } catch (Throwable t) {
            RuntimeLogger.w(TAG, "scaled_residual err: " + t.getClass().getSimpleName() + ": " + t.getMessage());
            return false;
        } finally {
            if (styledSmall != null && !styledSmall.isRecycled()) {
                styledSmall.recycle();
            }
            if (origSmall != null && !origSmall.isRecycled()) {
                origSmall.recycle();
            }
        }
    }

    private static void applyBilinearResidual(
            Bitmap dst, Bitmap origSmall, Bitmap styledSmall,
            int w, int h, int sw, int sh) {
        int[] oRow0 = new int[sw];
        int[] oRow1 = new int[sw];
        int[] sRow0 = new int[sw];
        int[] sRow1 = new int[sw];
        int[] dstRow = new int[w];
        int cachedY0 = -1;
        int cachedY1 = -1;
        int maxY = sh - 1;
        for (int y = 0; y < h; y++) {
            int yQ8 = ((y * 2 + 1) * sh * 128) / h - 128;
            if (yQ8 < 0) {
                yQ8 = 0;
            }
            int y0 = yQ8 >> 8;
            if (y0 > maxY) {
                y0 = maxY;
            }
            int y1 = y0 + 1;
            if (y1 > maxY) {
                y1 = maxY;
            }
            int wy = yQ8 - (y0 << 8);
            if (wy < 0) {
                wy = 0;
            } else if (wy > 256) {
                wy = 256;
            }
            if (y0 != cachedY0) {
                origSmall.getPixels(oRow0, 0, sw, 0, y0, sw, 1);
                styledSmall.getPixels(sRow0, 0, sw, 0, y0, sw, 1);
                cachedY0 = y0;
            }
            if (y1 != cachedY1) {
                if (y1 == y0) {
                    System.arraycopy(oRow0, 0, oRow1, 0, sw);
                    System.arraycopy(sRow0, 0, sRow1, 0, sw);
                } else {
                    origSmall.getPixels(oRow1, 0, sw, 0, y1, sw, 1);
                    styledSmall.getPixels(sRow1, 0, sw, 0, y1, sw, 1);
                }
                cachedY1 = y1;
            }
            dst.getPixels(dstRow, 0, w, 0, y, w, 1);
            blendRowResidual(dstRow, oRow0, oRow1, sRow0, sRow1, w, sw, wy);
            dst.setPixels(dstRow, 0, w, 0, y, w, 1);
        }
    }

    private static void blendRowResidual(
            int[] dstRow, int[] oRow0, int[] oRow1, int[] sRow0, int[] sRow1,
            int w, int sw, int wy) {
        int iwy = 256 - wy;
        int maxX = sw - 1;
        for (int x = 0; x < w; x++) {
            int xQ8 = ((x * 2 + 1) * sw * 128) / w - 128;
            if (xQ8 < 0) {
                xQ8 = 0;
            }
            int x0 = xQ8 >> 8;
            if (x0 > maxX) {
                x0 = maxX;
            }
            int x1 = x0 + 1;
            if (x1 > maxX) {
                x1 = maxX;
            }
            int wx = xQ8 - (x0 << 8);
            if (wx < 0) {
                wx = 0;
            } else if (wx > 256) {
                wx = 256;
            }
            int iwx = 256 - wx;
            int w00 = iwx * iwy;
            int w10 = wx * iwy;
            int w01 = iwx * wy;
            int w11 = wx * wy;

            int p00o = oRow0[x0];
            int p10o = oRow0[x1];
            int p01o = oRow1[x0];
            int p11o = oRow1[x1];
            int p00s = sRow0[x0];
            int p10s = sRow0[x1];
            int p01s = sRow1[x0];
            int p11s = sRow1[x1];

            int dR = ((((p00s >> 16) & 0xFF) - ((p00o >> 16) & 0xFF)) * w00
                    + (((p10s >> 16) & 0xFF) - ((p10o >> 16) & 0xFF)) * w10
                    + (((p01s >> 16) & 0xFF) - ((p01o >> 16) & 0xFF)) * w01
                    + (((p11s >> 16) & 0xFF) - ((p11o >> 16) & 0xFF)) * w11) >> 16;
            int dG = ((((p00s >> 8) & 0xFF) - ((p00o >> 8) & 0xFF)) * w00
                    + (((p10s >> 8) & 0xFF) - ((p10o >> 8) & 0xFF)) * w10
                    + (((p01s >> 8) & 0xFF) - ((p01o >> 8) & 0xFF)) * w01
                    + (((p11s >> 8) & 0xFF) - ((p11o >> 8) & 0xFF)) * w11) >> 16;
            int dB = (((p00s & 0xFF) - (p00o & 0xFF)) * w00
                    + ((p10s & 0xFF) - (p10o & 0xFF)) * w10
                    + ((p01s & 0xFF) - (p01o & 0xFF)) * w01
                    + ((p11s & 0xFF) - (p11o & 0xFF)) * w11) >> 16;

            int px = dstRow[x];
            int r = ((px >> 16) & 0xFF) + dR;
            int g = ((px >> 8) & 0xFF) + dG;
            int b = (px & 0xFF) + dB;
            if (r < 0) {
                r = 0;
            } else if (r > 255) {
                r = 255;
            }
            if (g < 0) {
                g = 0;
            } else if (g > 255) {
                g = 255;
            }
            if (b < 0) {
                b = 0;
            } else if (b > 255) {
                b = 255;
            }
            dstRow[x] = (px & 0xFF000000) | (r << 16) | (g << 8) | b;
        }
    }
}
