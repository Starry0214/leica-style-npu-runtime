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
package io.leicart.style.backends;

import android.content.Context;
import android.graphics.Bitmap;

import io.leicart.style.RuntimeLogger;
import io.leicart.style.StyleBackend;
import io.leicart.style.StyleRequest;

/**
 * Skeleton template for implementing a new NPU/GPU accelerator backend.
 *
 * <p>See {@code docs/02-adding-new-npu-backend.md} for the exact tensor contract,
 * quantization range, rotation rules, and acceptance criteria.</p>
 */
public final class ExampleNpuBackend implements StyleBackend {

    private static final String TAG = "ExampleNpuBackend";

    @Override
    public String name() {
        return "example-npu";
    }

    @Override
    public boolean isAvailable(Context ctx) {
        // TODO: Detect your target NPU runtime / device node / vendor library here.
        // Never throw exceptions; return false if unsupported.
        return false;
    }

    @Override
    public int maxNativeLongSide() {
        // Return 4096 if your NPU graph has a fixed 12MP canvas ceiling, or 0 if unbounded.
        return 4096;
    }

    @Override
    public int maxNativeShortSide() {
        return 3072;
    }

    @Override
    public boolean apply(Context ctx, Bitmap bitmap, StyleRequest request) {
        // TODO: Execute your accelerator pipeline in-place on `bitmap` (ARGB_8888, mutable):
        //   1. Portrait -> rotate CCW 90 deg before inference, CW 90 deg after.
        //   2. Stage A: 4x4 box downsample -> optional 256x256 selfie_seg mask -> 48px BORDER_REFLECT
        //               -> styletrans_{low|high} [1,3,864,1120] + [1,1,864,1120] -> [1,3,864,1120].
        //   3. Stage B: 48-tile colorfix [1,6,544,544] -> [1,3,544,544] with 16px margin crop.
        //   4. Return false on any runtime error so StyleBackendRouter falls back safely to ORT CPU.
        RuntimeLogger.w(TAG, "ExampleNpuBackend is a template stub");
        return false;
    }
}
