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

import android.os.Process;

import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import io.leicart.style.RuntimeLogger;

/**
 * Lock-free intra-row worker for {@code colorfix_544x544.onnx}.
 *
 * <p>All 8 tiles within a row {@code ty} read from immutable source buffers ({@code big / top16}
 * and {@code styledSmall}) and write to disjoint column ranges {@code [tx..tx+512)} in {@code rowOut},
 * sharing a single read-only {@code OrtSession}.</p>
 */
final class StyleOrtTileWorker implements Runnable {

    private static final String TAG = "StyleOrtExecutor";

    private final Object mEnv;
    private final Object mSession;
    private final Method mMk;
    private final Method mRun;
    private final long[] mShape;
    private final byte[] mStyledSmall;
    private final byte[] mBig;
    private final byte[] mTop16;
    private final byte[] mRowOut;
    private final int mTy;
    private final int mNumCols;
    private final AtomicInteger mNextCol;
    private final AtomicBoolean mFailed;
    private final FloatBuffer mFb;

    StyleOrtTileWorker(
            Object env, Object session, Method mk, Method run, long[] shape,
            byte[] styledSmall, byte[] big, byte[] top16, byte[] rowOut,
            int ty, int numCols, AtomicInteger nextCol, AtomicBoolean failed, FloatBuffer fb) {
        mEnv = env;
        mSession = session;
        mMk = mk;
        mRun = run;
        mShape = shape;
        mStyledSmall = styledSmall;
        mBig = big;
        mTop16 = top16;
        mRowOut = rowOut;
        mTy = ty;
        mNumCols = numCols;
        mNextCol = nextCol;
        mFailed = failed;
        if (fb != null) {
            mFb = fb;
        } else {
            ByteBuffer raw = ByteBuffer.allocateDirect(StyleOrtExecutor.BUF_X6_FLOATS * 4)
                    .order(ByteOrder.nativeOrder());
            mFb = raw.asFloatBuffer();
        }
    }

    @Override
    public void run() {
        try {
            Process.setThreadPriority(Process.THREAD_PRIORITY_MORE_FAVORABLE);
        } catch (Throwable ignored) {
        }
        while (!mFailed.get()) {
            int col = mNextCol.getAndIncrement();
            if (col >= mNumCols) {
                break;
            }
            int tx = col * StyleOrtExecutor.STEP;
            if (!runTile(tx)) {
                mFailed.set(true);
                break;
            }
        }
    }

    private boolean runTile(int tx) {
        Object tX6 = null;
        Object res = null;
        try {
            StyleOrtExecutor.fillColorfixTileClean(mStyledSmall, mBig, mTop16, mFb, mTy, tx);
            tX6 = mMk.invoke(null, mEnv, mFb, mShape);
            Map<String, Object> feed = new HashMap<String, Object>();
            feed.put("x6", tX6);
            res = mRun.invoke(mSession, feed);
            FloatBuffer outFb = StyleOrtExecutor.extractOutputFloatBuffer(res);
            if (!StyleOrtExecutor.isOutputSane(outFb, 3 * 544 * 544)) {
                RuntimeLogger.w(TAG, "colorfix tile output sanity check failed");
                return false;
            }
            StyleOrtExecutor.writeTileCenterToRow(outFb, mRowOut, mTy, tx);
            StyleOrtExecutor.onColorfixTileDone();
            return true;
        } catch (Throwable t) {
            RuntimeLogger.e(TAG, "tileWorker fail y=" + mTy + " x=" + tx + " err=" + t.getClass().getSimpleName());
            return false;
        } finally {
            StyleOrtExecutor.closeQuietly(res);
            StyleOrtExecutor.closeQuietly(tX6);
        }
    }
}
