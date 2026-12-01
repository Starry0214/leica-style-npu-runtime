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

/**
 * Optional progress listener invoked during multi-stage inference (e.g. CPU/XNNPACK fallback).
 */
public interface ProgressCallback {

    /**
     * Reports coarse stage progress in [0, 100].
     */
    void onProgress(int percent, String stage);

    /**
     * Reports successful completion of style transfer on a backend.
     */
    void onComplete(String backendName, long elapsedMs);
}
