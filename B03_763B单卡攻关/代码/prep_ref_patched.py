"""Prepare a torch-2.4-runnable copy of the official reference model for
differential verification:
  * dtype tokens float4_e2m1fn_x2 / float8_e8m0fnu -> uint8 (representation
    only; the bf16 oracle path never constructs them)
  * shim modules: kernel.py (torch stubs), image_processor.py, vision.py
Usage: python prep_ref_patched.py [--ref DIR] [--out DIR]
"""
import argparse
import os
import re
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=os.path.join(os.path.dirname(__file__), "ref"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "ref_patched"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # copy reference sources
    for fn in ("model.py", "engram.py", "generate.py", "convert.py"):
        src = os.path.join(args.ref, fn)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(args.out, fn))

    # patch model.py dtype tokens
    p = os.path.join(args.out, "model.py")
    s = open(p).read()
    s = s.replace("torch.float4_e2m1fn_x2", "torch.uint8")
    s = s.replace("torch.float8_e8m0fnu", "torch.uint8")
    open(p, "w").write(s)
    print("patched model.py:",
          s.count("torch.uint8"), "uint8 replacements")

    # kernel.py shim -> re-export the torch stubs
    with open(os.path.join(args.out, "kernel.py"), "w") as f:
        f.write("import sys, os\n")
        f.write("sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))\n")
        f.write("from ref_kernel_stub import (act_quant, fp4_act_quant, fp4_gemm, "
                "fp8_gemm, hc_split_sinkhorn, sparse_attn)  # noqa: F401\n")

    # image_processor shim (text-only path never uses these beyond import)
    with open(os.path.join(args.out, "image_processor.py"), "w") as f:
        f.write("IMAGE = 0\nIMAGE_START = 1\nIMAGE_END = 2\nIMAGE_NEW_LINE = 3\n"
                "TEXT = -1\n")

    # vision shim (vision_n_layers=0 -> never constructed)
    with open(os.path.join(args.out, "vision.py"), "w") as f:
        f.write("class ViT:\n    def __init__(self, *a, **k): raise RuntimeError('vision disabled')\n"
                "class Aligner:\n    def __init__(self, *a, **k): raise RuntimeError('vision disabled')\n")

    print("wrote shims:", os.listdir(args.out))


if __name__ == "__main__":
    main()
