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
import android.os.Build;

import java.io.File;
import java.util.Locale;

/**
 * Hardware capability probe, runtime circuit breaker, and debug-flag resolver.
 *
 * <p>Routing precedence:
 * <ol>
 *   <li>Debug override flags ({@code force_ort_m9.flag} or {@code dsp.off.flag}) -&gt; CPU fallback</li>
 *   <li>Runtime circuit breaker ({@link #tripNpuFallback(String)}) -&gt; CPU fallback</li>
 *   <li>One-time SoC &amp; FastRPC device node probe ({@code /dev/fastrpc-cdsp}, {@code /dev/adsprpc-smd})</li>
 * </ol></p>
 */
public final class HardwareCaps {

    private static final String TAG = "StyleRuntimeCaps";

    private static volatile int sProbedRoute = 0; // 0=unprobed, 1=QNN_HTP_CANDIDATE, 2=CPU_FALLBACK
    private static volatile boolean sTripped = false;
    private static volatile String sSocInfo = "";
    private static volatile String sReason = "";
    private static volatile File sCustomFlagDir = null;

    private HardwareCaps() {
    }

    /**
     * Optionally overrides the directory used to look up runtime debug flags.
     */
    public static void setFlagDir(File dir) {
        sCustomFlagDir = dir;
    }

    public static File resolveFlagDir(Context ctx) {
        File custom = sCustomFlagDir;
        if (custom != null) {
            return custom;
        }
        if (ctx != null) {
            try {
                File ext = ctx.getExternalFilesDir(null);
                if (ext != null) {
                    return ext;
                }
                return ctx.getFilesDir();
            } catch (Throwable ignored) {
            }
        }
        return null;
    }

    public static boolean hasFlag(Context ctx, String flagName) {
        if (flagName == null) {
            return false;
        }
        try {
            File dir = resolveFlagDir(ctx);
            return dir != null && new File(dir, flagName).exists();
        } catch (Throwable ignored) {
            return false;
        }
    }

    public static boolean isForceCpu(Context ctx) {
        return hasFlag(ctx, "force_ort_m9.flag") || hasFlag(ctx, "dsp.off.flag");
    }

    public static boolean isTripped() {
        return sTripped;
    }

    public static void resetCircuitBreaker() {
        sTripped = false;
    }

    public static void tripNpuFallback(String reason) {
        if (!sTripped) {
            sTripped = true;
            RuntimeLogger.w(TAG, "caps trip -> CPU_FALLBACK reason=" + reason + " soc=" + sSocInfo);
        }
    }

    /**
     * Returns {@code true} if the device appears to be a Qualcomm platform exposing FastRPC/CDSP nodes.
     */
    public static boolean isQualcommHtpCandidate() {
        int r = sProbedRoute;
        if (r == 0) {
            r = probeOnce();
        }
        return r == 1;
    }

    public static boolean shouldUseCpuFallback(Context ctx) {
        if (isForceCpu(ctx) || sTripped) {
            return true;
        }
        return !isQualcommHtpCandidate();
    }

    public static String getSocSummary() {
        if (sProbedRoute == 0) {
            probeOnce();
        }
        return sSocInfo;
    }

    private static synchronized int probeOnce() {
        if (sProbedRoute != 0) {
            return sProbedRoute;
        }
        String mfg = readSocManufacturer();
        String hw = safeLower(Build.HARDWARE);
        String board = safeLower(Build.BOARD);
        sSocInfo = mfg + "/" + hw + "/" + board;

        boolean isQcom = isQualcomm(mfg, hw, board);
        boolean hasHtpDev = hasFastRpcDevice();
        if (!isQcom) {
            sProbedRoute = 2;
            sReason = "non_qualcomm";
        } else if (!hasHtpDev) {
            sProbedRoute = 2;
            sReason = "no_fastrpc_dev";
        } else {
            sProbedRoute = 1;
            sReason = "qcom_htp_ready";
        }
        RuntimeLogger.i(TAG, "caps soc=" + sSocInfo
                + " qcom=" + (isQcom ? "1" : "0")
                + " htp=" + (hasHtpDev ? "1" : "0")
                + " route=" + (sProbedRoute == 1 ? "NPU_CANDIDATE" : "CPU_FALLBACK")
                + " reason=" + sReason);
        return sProbedRoute;
    }

    private static String readSocManufacturer() {
        try {
            if (Build.VERSION.SDK_INT >= 31) {
                return safeLower(Build.SOC_MANUFACTURER);
            }
        } catch (Throwable ignored) {
        }
        return "";
    }

    private static String safeLower(String s) {
        return s == null ? "" : s.toLowerCase(Locale.US);
    }

    private static boolean isQualcomm(String mfg, String hw, String board) {
        if (mfg.contains("qualcomm") || mfg.contains("qti")) {
            return true;
        }
        if (hw.contains("qcom") || hw.contains("qualcomm")) {
            return true;
        }
        return board.startsWith("kalama")
                || board.startsWith("pineapple")
                || board.startsWith("sun")
                || board.startsWith("taro")
                || board.startsWith("lahaina")
                || board.startsWith("kona");
    }

    private static boolean hasFastRpcDevice() {
        try {
            return new File("/dev/fastrpc-cdsp").exists()
                    || new File("/dev/adsprpc-smd").exists()
                    || new File("/dev/adsprpc-smd-secure").exists();
        } catch (Throwable ignored) {
            return false;
        }
    }
}
