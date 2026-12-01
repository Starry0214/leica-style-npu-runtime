#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2026 Leica-Style NPU Runtime Contributors
# Licensed under the Apache License, Version 2.0
"""convert_ort_fp16.py -- Convert fp32 ONNX style models to FP16 with keep_io_types=True.

Keeping input/output tensors in fp32 allows zero changes to StyleOrtExecutor while
enabling ARMv8.2+ XNNPACK FP16 kernels (avoid dynamic int8 quantization on ORT CPU,
which is ~10x slower on dense conv networks).

Usage:
  pip install onnx onnxconverter-common
  python -X utf8 tools/convert_ort_fp16.py --in-dir ./models_fp32 --out-dir ./models_fp16
"""
import argparse
import hashlib
import os
import sys
import zlib
import onnx
from onnxconverter_common import float16

MODELS = [
    "styletrans_low_864x1120.onnx",
    "styletrans_high_864x1120.onnx",
    "colorfix_544x544.onnx",
]


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(65536)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert fp32 ONNX models to FP16 (keep_io_types=True)")
    ap.add_argument("--in-dir", required=True, help="Input directory containing fp32 ONNX models")
    ap.add_argument("--out-dir", required=True, help="Output directory for FP16 ONNX models")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for fn in MODELS:
        src = os.path.join(args.in_dir, fn)
        dst = os.path.join(args.out_dir, fn)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"Missing source model: {src}")
        m = onnx.load(src)
        m16 = float16.convert_float_to_float16(m, keep_io_types=True)
        onnx.save(m16, dst)
        sz = os.path.getsize(dst)
        with open(dst, "rb") as f:
            zsz = len(zlib.compress(f.read(), 6))
        print(f"{fn} {sz} {sha256_of(dst)}  (deflated={zsz} B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
