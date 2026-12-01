#!/usr/bin/env bash
# Copyright 2026 Leica-Style NPU Runtime Contributors
# Licensed under the Apache License, Version 2.0
#
# Cross-compile npu_probe.c into an AArch64 PIE executable (libnpuprobe_exec.so).
# Usage:
#   ANDROID_NDK_HOME=/path/to/ndk bash tools/npuprobe/build_npuprobe.sh [API_LEVEL] [--16k]

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
API_LEVEL="${1:-28}"
PAGE_FLAGS=()
if [[ "${2:-}" == "--16k" ]]; then
  PAGE_FLAGS+=("-Wl,-z,max-page-size=16384")
fi

NDK="${ANDROID_NDK_HOME:-${NDK_HOME:-}}"
if [[ -z "$NDK" || ! -d "$NDK" ]]; then
  echo "ERROR: Set ANDROID_NDK_HOME to your Android NDK directory." >&2
  exit 1
fi

HOST_TAG="linux-x86_64"
if [[ "$(uname -s)" == "Darwin" ]]; then
  HOST_TAG="darwin-x86_64"
fi

PREBUILT="$NDK/toolchains/llvm/prebuilt/$HOST_TAG/bin"
CC="$PREBUILT/clang"
READELF="$PREBUILT/llvm-readelf"

mkdir -p "$HERE/out"
OUT="$HERE/out/libnpuprobe_exec.so"

"$CC" \
  "--target=aarch64-linux-android${API_LEVEL}" \
  -O2 -fPIE -pie -Wall -Wextra -fno-omit-frame-pointer \
  "${PAGE_FLAGS[@]}" \
  -o "$OUT" \
  "$HERE/npu_probe.c" \
  -llog -ldl -lm

echo "OUT $OUT ($(wc -c < "$OUT") bytes)"
if [[ -x "$READELF" ]]; then
  "$READELF" -h -l "$OUT" | grep -E 'Type:|interpreter' || true
fi
