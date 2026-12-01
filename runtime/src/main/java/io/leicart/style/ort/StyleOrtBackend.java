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

import io.leicart.style.StyleBackend;
import io.leicart.style.StyleRequest;

/**
 * Universal ONNX Runtime CPU/XNNPACK fallback implementation of {@link StyleBackend}.
 */
public final class StyleOrtBackend implements StyleBackend {

    @Override
    public String name() {
        return "ort-cpu-xnnpack";
    }

    @Override
    public boolean isAvailable(Context ctx) {
        try {
            Class.forName("ai.onnxruntime.OrtEnvironment");
            return true;
        } catch (Throwable ignored) {
            return false;
        }
    }

    @Override
    public int maxNativeLongSide() {
        return 0; // Handled internally by StyleOrtExecutor (scales to 4096x3072 if needed)
    }

    @Override
    public int maxNativeShortSide() {
        return 0;
    }

    @Override
    public boolean apply(Context ctx, Bitmap bitmap, StyleRequest request) {
        return StyleOrtExecutor.apply(ctx, bitmap, request.lux, request.cct, request.progress);
    }
}
