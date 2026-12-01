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

import android.util.Log;

/**
 * Pluggable logging bridge for the inference runtime.
 * Defaults to standard {@link android.util.Log}; host apps may swap in their own sink.
 */
public final class RuntimeLogger {

    public interface Sink {
        void i(String tag, String msg);
        void w(String tag, String msg);
        void e(String tag, String msg, Throwable t);
    }

    private static volatile Sink sSink = null;

    private RuntimeLogger() {
    }

    public static void setSink(Sink sink) {
        sSink = sink;
    }

    public static void i(String tag, String msg) {
        Sink s = sSink;
        if (s != null) {
            s.i(tag, msg);
        } else {
            Log.i(tag, msg);
        }
    }

    public static void w(String tag, String msg) {
        Sink s = sSink;
        if (s != null) {
            s.w(tag, msg);
        } else {
            Log.w(tag, msg);
        }
    }

    public static void e(String tag, String msg) {
        e(tag, msg, null);
    }

    public static void e(String tag, String msg, Throwable t) {
        Sink s = sSink;
        if (s != null) {
            s.e(tag, msg, t);
        } else if (t != null) {
            Log.e(tag, msg, t);
        } else {
            Log.e(tag, msg);
        }
    }
}
