#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2026 Leica-Style NPU Runtime Contributors
# Licensed under the Apache License, Version 2.0
"""gen_dummy_models.py -- Generate lightweight contract-compliant dummy ONNX models.

Because proprietary production model weights cannot be redistributed in this repository,
this script generates 4 tiny, valid fp32 ONNX models matching the exact input/output
tensor names and shapes expected by StyleOrtExecutor and OrtBench:

  1. selfie_seg.onnx               : pixel_values[1,3,256,256] -> alphas[1,1,256,256]
  2. styletrans_low_864x1120.onnx  : rgb[1,3,864,1120], mask[1,1,864,1120] -> y[1,3,864,1120]
  3. styletrans_high_864x1120.onnx : rgb[1,3,864,1120], mask[1,1,864,1120] -> y[1,3,864,1120]
  4. colorfix_544x544.onnx         : x6[1,6,544,544] -> y[1,3,544,544]

Usage:
  pip install onnx numpy
  python -X utf8 tools/gen_dummy_models.py --out-dir ./dummy_models
"""
import argparse
import hashlib
import os
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(65536)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def make_selfie_seg(path: str) -> None:
    inp = helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [1, 3, 256, 256])
    out = helper.make_tensor_value_info("alphas", TensorProto.FLOAT, [1, 1, 256, 256])
    w = numpy_helper.from_array(np.full((1, 3, 1, 1), 0.1, dtype=np.float32), name="w_seg")
    b = numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="b_seg")
    conv = helper.make_node("Conv", ["pixel_values", "w_seg", "b_seg"], ["logits"])
    sig = helper.make_node("Sigmoid", ["logits"], ["alphas"])
    graph = helper.make_graph([conv, sig], "dummy_selfie_seg", [inp], [out], [w, b])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    onnx.save(model, path)


def make_styletrans(path: str, gain: float) -> None:
    rgb = helper.make_tensor_value_info("rgb", TensorProto.FLOAT, [1, 3, 864, 1120])
    mask = helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 1, 864, 1120])
    out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 864, 1120])

    # Concat(rgb, mask) -> [1,4,864,1120] -> 1x1 Conv -> [1,3,864,1120]
    w_arr = np.zeros((3, 4, 1, 1), dtype=np.float32)
    w_arr[0, 0, 0, 0] = gain
    w_arr[1, 1, 0, 0] = gain * 0.98
    w_arr[2, 2, 0, 0] = gain * 0.95
    w_arr[:, 3, 0, 0] = 0.02
    w = numpy_helper.from_array(w_arr, name="w_st")
    b = numpy_helper.from_array(np.array([0.01, 0.0, -0.01], dtype=np.float32), name="b_st")

    cat = helper.make_node("Concat", ["rgb", "mask"], ["x4"], axis=1)
    conv = helper.make_node("Conv", ["x4", "w_st", "b_st"], ["y"])
    graph = helper.make_graph([cat, conv], "dummy_styletrans", [rgb, mask], [out], [w, b])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    onnx.save(model, path)


def make_colorfix(path: str) -> None:
    x6 = helper.make_tensor_value_info("x6", TensorProto.FLOAT, [1, 6, 544, 544])
    out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 544, 544])

    # Blend 50% styled (ch 0..2) + 50% original high-res (ch 3..5)
    w_arr = np.zeros((3, 6, 1, 1), dtype=np.float32)
    for c in range(3):
        w_arr[c, c, 0, 0] = 0.5
        w_arr[c, c + 3, 0, 0] = 0.5
    w = numpy_helper.from_array(w_arr, name="w_cf")
    b = numpy_helper.from_array(np.zeros((3,), dtype=np.float32), name="b_cf")

    conv = helper.make_node("Conv", ["x6", "w_cf", "b_cf"], ["y"])
    graph = helper.make_graph([conv], "dummy_colorfix", [x6], [out], [w, b])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate dummy ONNX models matching the style runtime contract")
    ap.add_argument("--out-dir", default="dummy_models", help="Destination directory for generated ONNX files")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    jobs = [
        ("selfie_seg.onnx", lambda p: make_selfie_seg(p)),
        ("styletrans_low_864x1120.onnx", lambda p: make_styletrans(p, 0.96)),
        ("styletrans_high_864x1120.onnx", lambda p: make_styletrans(p, 1.00)),
        ("colorfix_544x544.onnx", lambda p: make_colorfix(p)),
    ]
    for name, fn in jobs:
        dst = os.path.join(args.out_dir, name)
        fn(dst)
        print(f"{name}  {os.path.getsize(dst)} B  sha256={sha256_of(dst)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
