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

/**
 * Unified backend contract for NPU / GPU / CPU style-transfer implementations.
 *
 * <p>Community contributors porting new accelerators (e.g. Qualcomm QNN HTP variants,
 * MediaTek NeuroPilot, Samsung ENN, Vulkan/OpenCL, NNAPI) should implement this interface
 * and register the backend with {@link StyleBackendRouter#registerAccelerator(StyleBackend)}.</p>
 */
public interface StyleBackend {

    /**
     * Short unique identifier (e.g. "qnn-htp", "mtk-neuropilot", "ort-cpu-xnnpack").
     */
    String name();

    /**
     * Fast hardware/runtime availability check. Must not throw.
     */
    boolean isAvailable(Context ctx);

    /**
     * Maximum canvas long-side supported natively without triggering downscale-residual guarding.
     * Return {@code 0} if the backend has no fixed upper bound.
     */
    int maxNativeLongSide();

    /**
     * Maximum canvas short-side supported natively without triggering downscale-residual guarding.
     * Return {@code 0} if the backend has no fixed upper bound.
     */
    int maxNativeShortSide();

    /**
     * Applies style transfer in-place on a mutable {@code ARGB_8888} bitmap.
     *
     * @return {@code true} on success; {@code false} to allow router fallback.
     */
    boolean apply(Context ctx, Bitmap bitmap, StyleRequest request);
}
