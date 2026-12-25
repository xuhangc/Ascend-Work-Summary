"""Offline converter: DeepSeek-V4.1-Flash-1214 safetensors -> runtime layout.

Reads the original checkpoint shards (FP8 e4m3 + E8M0 block scales for dense
weights, packed-FP4 (I8, 2 values/byte) + E8M0 scales for routed experts) and
writes, per input shard, a converted shard plus a manifest:

  * streamed weights (attn wq_a/wq_b/wkv/wo_b, routed experts w1/w2/w3):
    dequantised -> int8 per-(input-group 128, output-channel) requant, stored
    transposed [in, out] as "<name>.wq" (int8) + "<name>.ws" (bf16 [in/128, out])
    — the layout validated for torch_npu.npu_weight_quant_batchmatmul.
  * resident weights (wo_a dequantised to bf16; shared experts dequantised;
    norms / hc / gate / embed / head / compressor / indexer / engram q,k):
    dequantised to bf16/fp32 under the original name.
  * engram hash tables (layers.1/14 engram.embed): kept FP8 (uint8 + raw E8M0
    scale bytes) — gathered+dequantised per lookup at runtime.

Resumable: skips tensors whose output already exists. Usage:
  python convert_dsv41.py [--shards 'model-*.safetensors'] [--out converted/]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from glob import glob

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dsv41_quant import (FP4_TABLE, dequant_fp4_weight, dequant_fp8_weight,
                         requant_int8)

CKPT_DIR = "/root/work/models/DSv41"
INT8_GROUP = 128

# tensors kept FP8 on host (gathered at runtime): engram hash tables
FP8_TABLE_NAMES = (".engram.embed.weight",)
# weights dequantised to resident bf16 (never int8-streamed)
RESIDENT_DEQUANT_SUFFIXES = (
    ".wo_a.weight",                      # block-diagonal einsum weight (bf16 in ref)
    ".ffn.shared_experts.w1.weight",
    ".ffn.shared_experts.w2.weight",
    ".ffn.shared_experts.w3.weight",
)
# streamed as int8
STREAM_SUFFIXES = (
    ".attn.wq_a.weight", ".attn.wq_b.weight", ".attn.wkv.weight",
    ".attn.wo_b.weight", ".indexer.wq_b.weight", ".engram.wkv.weight",
)
STREAM_EXPERT = ".ffn.experts."


def read_header(path: str):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return header, 8 + n


def read_tensor(path: str, header: dict, base: int, name: str, dtype: str,
                shape: list) -> torch.Tensor:
    off, end = header[name]["data_offsets"]
    nbytes = end - off
    with open(path, "rb") as f:
        f.seek(base + off)
        raw = f.read(nbytes)
    arr = np.frombuffer(raw, dtype=np.uint8)
    t = torch.from_numpy(arr.copy())
    if dtype == "F8_E4M3":
        return t.view(torch.float8_e4m3fn).reshape(shape)
    if dtype == "F8_E8M0":
        return t.reshape(shape)                      # raw bytes; decode on use
    if dtype == "BF16":
        return t.view(torch.bfloat16).reshape(shape)
    if dtype == "F32":
        return t.view(torch.float32).reshape(shape)
    if dtype == "I8":
        return t.view(torch.int8).reshape(shape)
    if dtype == "U8":
        return t.reshape(shape)
    if dtype == "F16":
        return t.view(torch.float16).reshape(shape)
    raise ValueError(f"unsupported dtype {dtype} for {name}")


def convert_tensor(name: str, w: torch.Tensor, scale: torch.Tensor | None,
                   dtype: str):
    """Returns dict of output tensors for one checkpoint tensor."""
    out = {}
    is_fp8 = dtype == "F8_E4M3"
    is_fp4 = dtype == "I8" and name.endswith(".weight") and scale is not None \
        and w.dim() == 2 and w.shape[1] % 2 == 0 and not name.endswith(
            ("gate.weight", "bias"))
    if name.endswith(FP8_TABLE_NAMES) or ".engram.embed" in name:
        # keep fp8 table as-is (uint8 bytes + raw scale bytes)
        out[name] = w.view(torch.uint8) if w.dtype == torch.float8_e4m3fn else w
        return out, "fp8table"
    if is_fp8 or is_fp4:
        assert scale is not None, f"{name} quantised weight without scale"
        if is_fp8:
            w_deq = dequant_fp8_weight(w, scale)          # [out, in] fp32
        else:
            w_deq = dequant_fp4_weight(w, scale)          # [out, in] fp32
        streamed = (name.endswith(STREAM_SUFFIXES) or STREAM_EXPERT in name)
        if streamed:
            wq, ws = requant_int8(w_deq, group=INT8_GROUP)  # wq [in,out], ws [in/g,out]
            base = name[: -len(".weight")]
            out[base + ".wq"] = wq
            out[base + ".ws"] = ws.to(torch.bfloat16)
            return out, "int8"
        # resident dequantised
        out[name] = w_deq.to(torch.bfloat16)
        return out, "bf16"
    # plain bf16/fp32
    out[name] = w
    return out, ("bf16" if dtype == "BF16" else "fp32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT_DIR)
    ap.add_argument("--out", default=os.path.join(CKPT_DIR, "converted"))
    ap.add_argument("--shards", default="model-*.safetensors")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-shard", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import time as _time
    torch.set_num_threads(8)  # small tensors: very high thread counts thrash
    manifest_path = os.path.join(args.out, "manifest.json")
    manifest = {}
    if os.path.exists(manifest_path):
        manifest = json.load(open(manifest_path))

    shards = sorted(glob(os.path.join(args.ckpt, args.shards)))
    # only process shards whose download fully completed (size matches manifest)
    expected = {}
    fjson = os.path.join(args.ckpt, "meta", "files.json")
    if os.path.exists(fjson):
        fd = json.load(open(fjson))
        for f in (fd.get("Data") or {}).get("Files") or []:
            if f.get("Type") != "tree":
                expected[os.path.basename(f["Path"])] = f.get("Size", 0)
    shards = [s for s in shards
              if expected.get(os.path.basename(s), -1) > 0
              and os.path.getsize(s) == expected[os.path.basename(s)]]
    if args.only_shard:
        shards = [s for s in shards if os.path.basename(s) == args.only_shard]
    n_pending = len(glob(os.path.join(args.ckpt, args.shards))) - len(shards)
    print(f"{len(shards)} complete shards, {n_pending} pending", flush=True)
    if args.limit:
        shards = shards[: args.limit]

    from safetensors import safe_open  # noqa: F401  (only for index fallback)

    # A shard is "done" iff its conv file has a sibling <conv>.done marker.
    # (Marker files are unambiguous; a manifest key list got polluted by
    # naming mismatches between original and .conv basenames.)
    for si, shard in enumerate(shards):
        base_name = os.path.basename(shard)
        out_name = base_name.replace(".safetensors", ".conv.safetensors")
        out_path = os.path.join(args.out, out_name)
        marker = out_path + ".done"
        if os.path.exists(marker) and os.path.exists(out_path):
            print(f"[{si + 1}/{len(shards)}] {base_name}: already converted (done)",
                  flush=True)
            continue
        header, base = read_header(shard)
        names = [k for k in header if k != "__metadata__"]
        # convert ALL tensors of the shard (no per-tensor manifest skip): a
        # partial re-conversion would otherwise overwrite the conv file with
        # only the not-yet-in-manifest tensors, dropping resident ones while
        # the manifest still points at them. Shard-level `.done` markers handle
        # "already converted"; within a shard we always write a complete file.
        todo = names
        print(f"[{si + 1}/{len(shards)}] {base_name}: {len(todo)} tensors", flush=True)

        # gather scales by prefix
        scales = {}
        for n in names:
            if n.endswith(".scale"):
                scales[n[: -len(".scale")]] = n

        converted = {}
        kinds = {}
        t_shard = _time.time()
        for i, name in enumerate(todo):
            meta = header[name]
            w = read_tensor(shard, header, base, name, meta["dtype"], meta["shape"])
            wbase = name[: -len(".weight")] if name.endswith(".weight") else name
            sname = scales.get(wbase)
            scale = None
            if sname is not None:
                sm = header[sname]
                scale = read_tensor(shard, header, base, sname, sm["dtype"], sm["shape"])
            outs, kind = convert_tensor(name, w, scale, meta["dtype"])
            for k, v in outs.items():
                converted[k] = v.contiguous()
                manifest[k] = {"file": out_name, "kind": kind,
                               "shape": list(v.shape), "dtype": str(v.dtype)}
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(todo)} ({_time.time() - t_shard:.0f}s)", flush=True)

        # write converted shard (simple custom format: json header + raw blobs,
        # same layout as safetensors so we can reuse safetensors reading)
        _write_safetensors(out_path, converted)
        # free
        del converted
        open(out_path + ".done", "w").close()  # completion marker
        json.dump(manifest, open(manifest_path, "w"))
        print(f"  wrote {out_path} ({os.path.getsize(out_path) / 1e9:.1f} GB) "
              f"in {_time.time() - t_shard:.0f}s", flush=True)

    print("CONVERTER-DONE", flush=True)


def _write_safetensors(path: str, tensors: dict):
    """Minimal safetensors writer (little-endian, json header + data section)."""
    import struct as st
    header = {}
    offsets = {}
    blob = bytearray()
    for name, t in tensors.items():
        t = t.contiguous()
        nbytes = t.numel() * t.element_size()
        offsets[name] = (len(blob), len(blob) + nbytes)
        blob += t.view(torch.uint8).numpy().tobytes()
        dt = {torch.bfloat16: "BF16", torch.float32: "F32", torch.int8: "I8",
              torch.uint8: "U8", torch.float16: "F16", torch.int64: "I64",
              torch.float8_e4m3fn: "F8_E4M3"}.get(t.dtype)
        if dt is None:
            raise ValueError(f"cannot store dtype {t.dtype}")
        header[name] = {"dtype": dt, "shape": list(t.shape),
                        "data_offsets": offsets[name]}
    hj = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(st.pack("<Q", len(hj)))
        f.write(hj)
        f.write(blob)


if __name__ == "__main__":
    main()
