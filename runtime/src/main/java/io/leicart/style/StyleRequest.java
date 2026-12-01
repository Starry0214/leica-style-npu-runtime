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
 * Immutable parameters for a single style-transfer invocation.
 */
public final class StyleRequest {

    public final int styleId;
    public final int lux;
    public final int cct;
    public final ProgressCallback progress;

    public StyleRequest(int styleId, int lux, int cct) {
        this(styleId, lux, cct, null);
    }

    public StyleRequest(int styleId, int lux, int cct, ProgressCallback progress) {
        this.styleId = styleId;
        this.lux = lux;
        this.cct = cct;
        this.progress = progress;
    }
}
