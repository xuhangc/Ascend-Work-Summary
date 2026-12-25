"""DeepSeek-V4.1-Flash-1214 (763B MoE) single-910B2 generation runner.

The dev-env container is capped at 320GB (cgroup memory.max), far below the
763B weight footprint (~570GB int8 + 196GB engram). So weights are NOT held
resident in host RAM: the big sparse tensors (routed-expert int8 weights and
engram fp8 tables, ~740GB) are mmap'd from the converted shards and read on
demand (page cache is reclaimable -> no OOM), while the small dense/resident
tensors (~35GB) are read into RAM. The RoCE filesystem reads at ~1.8GB/s, so
per-token expert streaming costs a few seconds.

Memory layout (320GB cgroup / 64GB HBM):
  HBM  : resident bf16 + expert scales + shared int8 buf + KV + activations
  HOST anon   : dense/resident weights + attn int8 + scales (~35GB) + activations
  HOST pagecache: mmap'd experts + engram tables (reclaimable, ~270GB hot)

Usage:
  python run_dsv41.py --prompt "你好，介绍一下你自己" --max-new-tokens 64
"""
from __future__ import annotations

import argparse
import json
import mmap
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch_npu  # noqa: E402  (registers npu device)

from dsv41_model import DSV41Args, DSV41Model  # noqa: E402

CKPT = "/root/work/models/DSv41"
CONV = os.path.join(CKPT, "converted")
META = os.path.join(CKPT, "meta")


def log(msg):
    print(f"[run_dsv41 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_manifest():
    m = json.load(open(os.path.join(CONV, "manifest.json")))
    # drop metadata keys (e.g. "_done_shards") so only tensor entries remain
    return {k: v for k, v in m.items() if not k.startswith("_")}


def group_by_file(manifest):
    by_file = defaultdict(list)
    for name, meta in manifest.items():
        by_file[meta["file"]].append(name)
    return by_file


# mmap'd conv files stay open for the whole process (tensors view into them)
_MMAPS = []


def _open_mmap(path):
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    _MMAPS.append((f, mm))
    return mm


def read_tensor_mm(mm, header, base, name, dtype, shape):
    """Return a tensor that VIEWS the mmap'd file region (no RAM copy)."""
    off, end = header[name]["data_offsets"]
    n = end - off
    arr = np.frombuffer(mm, dtype=np.uint8, count=n, offset=base + off)
    t = torch.from_numpy(arr)  # uint8, shares the mmap, no copy
    td = _ST_DTYPE[dtype]
    if td == torch.uint8:
        return t.reshape(shape)
    return t.view(td).reshape(shape)


def _needs_mmap(name):
    """The ~740GB sparse tensors are mmap'd; everything else goes to RAM."""
    if ".engram.embed.weight" in name:
        return True
    if ".ffn.experts." in name and name.endswith(".wq"):
        return True
    return False


def load_weights(manifest, device, pin=True, want_engram=True):
    """Read converted shards once; sort tensors into resident / int8 / engram."""
    by_file = group_by_file(manifest)
    weights = {}          # resident bf16/fp32 tensors (moved to device later)
    int8_store = {}       # base -> (wq host int8 [in,out], ws bf16 [in/g,out])
    engram_tables = {}    # layer_hash_index -> (table uint8 [rows,dim], scale bytes)
    engram_layer_of = {}  # map "layers.N.engram.embed" -> hash index

    files = sorted(by_file)
    for fi, fn in enumerate(files):
        path = os.path.join(CONV, fn)
        if not os.path.exists(path):
            log(f"WARN missing converted shard {fn}, skipping")
            continue
        from convert_dsv41 import read_header, read_tensor
        header, base = read_header(path)
        names = by_file[fn]
        mm = None  # lazy mmap for this file (opened only if a big tensor needs it)
        for i, name in enumerate(names):
            meta = manifest[name]
            kind = meta["kind"]
            # original E8M0 ".scale" tensors are raw bytes consumed during
            # dequantisation; the model uses the requantised ".ws" (int8 kind)
            # or the dequantised bf16 weight — never the raw scale. Skip them.
            if name.endswith(".scale"):
                continue
            # use the converted file's OWN header dtype/shape (authoritative)
            hmeta = header[name]
            shape = hmeta["shape"]
            dt = hmeta["dtype"]
            if _needs_mmap(name):
                if mm is None:
                    mm = _open_mmap(path)
                t = read_tensor_mm(mm, header, base, name, dt, shape)
            else:
                t = read_tensor(path, header, base, name, dt, shape)
            if kind == "int8":
                if not name.endswith(".wq"):
                    continue  # ".ws" scale entries are read with their ".wq"
                # name is "<base>.wq"; scale is "<base>.ws"
                base_name = name[: -len(".wq")]
                wq = t  # [in, out] int8 (mmap-backed for experts, RAM for attn)
                ws_name = base_name + ".ws"
                if ws_name in manifest:
                    sm = manifest[ws_name]
                    shm = header[ws_name]
                    ws = read_tensor(path, header, base, ws_name,
                                     shm["dtype"], shm["shape"])
                else:
                    raise KeyError(f"missing scale for {name}")
                # NOTE: expert .wq is mmap-backed; pin_memory does not apply,
                # so streaming copies from it are synchronous (page-cached).
                int8_store[base_name] = (wq, ws)
            elif kind == "fp8table":
                # engram hash table: "<layer>.engram.embed.weight" (uint8) + .scale
                if ".engram.embed" not in name:
                    weights[name] = t
                    continue
                if not want_engram:
                    continue  # skip 196GB/layer tables + scales when disabled
                if name.endswith(".scale"):
                    continue  # scale loaded together with its table below
                layer = int(name.split(".")[1])
                hidx = _engram_hash_index(layer)
                scale_name = name[: -len(".weight")] + ".scale"
                scale_t = None
                if scale_name in manifest and scale_name in header:
                    shs = header[scale_name]
                    scale_t = read_tensor(path, header, base, scale_name,
                                          shs["dtype"], shs["shape"])
                engram_tables[hidx] = (t, scale_t)
                engram_layer_of[layer] = hidx
            else:
                weights[name] = t
            if (i + 1) % 500 == 0:
                log(f"  {fn}: {i + 1}/{len(names)} tensors")
        log(f"loaded {fn} ({fi + 1}/{len(files)}): resident={len(weights)} "
            f"int8={len(int8_store)} engram={len(engram_tables)}")
    return weights, int8_store, engram_tables, engram_layer_of


_ST_DTYPE = {"BF16": torch.bfloat16, "F32": torch.float32, "I8": torch.int8,
             "U8": torch.uint8, "F16": torch.float16, "F8_E4M3": torch.float8_e4m3fn,
             "F8_E8M0": torch.uint8, "I64": torch.int64}


def _st_dtype(s):
    return _ST_DTYPE[s]


_ENGRAM_LAYER_IDS = (1, 14)


def _engram_hash_index(layer):
    # engram_layer_ids order -> index (layers 1, 14 -> 0, 1)
    return sorted(_ENGRAM_LAYER_IDS).index(layer)


def build_model(args, weights, int8_store, engram_tables, device, use_engram):
    model = DSV41Model(args, weights, device=device,
                       int8_store=int8_store if args.mode == "stream" else None,
                       engram_tables=engram_tables if use_engram else None)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="你好，请介绍一下你自己。")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--thinking-mode", default="chat", choices=["chat", "thinking"])
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--no-engram", action="store_true")
    ap.add_argument("--no-pin", action="store_true", default=False)
    ap.add_argument("--pin", action="store_true", default=False)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    args_cli = ap.parse_args()

    # ---- config ----
    # use the OFFICIAL INFERENCE config (field names match DSV41Args exactly:
    # dim/n_heads/n_layers/...); the HF config uses hidden_size/num_attention_heads
    cfg_path = os.path.join(CKPT, "ref", "config.json")
    if not os.path.exists(cfg_path):
        cfg_path = os.path.join(META, "config.json")
    cfg = json.load(open(cfg_path))
    dsv_args = DSV41Args.from_checkpoint_config(
        cfg, mode="stream", max_seq_len=args_cli.max_seq,
        emu_act_quant=False)
    if args_cli.no_engram:
        dsv_args.engram_layer_ids = ()
    use_engram = bool(dsv_args.engram_layer_ids)
    log(f"config: {dsv_args.n_layers} layers, dim={dsv_args.dim}, "
        f"experts={dsv_args.n_routed_experts} top-{dsv_args.n_activated_experts}, "
        f"engram={use_engram}, mode=stream")

    # ---- tokenizer ----
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(META)
    log(f"tokenizer loaded: vocab={len(tok)}")

    # ---- weights ----
    manifest = load_manifest()
    log(f"manifest: {len(manifest)} tensors")
    weights, int8_store, engram_tables, engram_layer_of = load_weights(
        manifest, args_cli.device, pin=args_cli.pin, want_engram=use_engram)
    log(f"resident tensors: {len(weights)}, int8 streams: {len(int8_store)}, "
        f"engram tables: {len(engram_tables)}")

    # ---- model ----
    model = build_model(dsv_args, weights, int8_store, engram_tables,
                        args_cli.device, use_engram)
    log("model built")

    # ---- engram hasher ----
    engram_hasher = None
    if use_engram:
        sys.path.insert(0, os.path.join(HERE, "ref_patched"))
        from engram import EngramLayout, NgramHashState
        layout = EngramLayout.from_args(_RefArgsForEngram(dsv_args))
        engram_hasher = NgramHashState(_RefArgsForEngram(dsv_args), layout, tok)
        log("engram hasher built")

    # ---- tokenise prompt ----
    sys.path.insert(0, os.path.join(HERE, "ref_patched"))
    from encoding import encode_messages, tokenize_prompt
    messages = [{"role": "user", "content": args_cli.prompt}]
    prompt_obj = encode_messages(messages, thinking_mode=args_cli.thinking_mode)
    prompt_ids = tokenize_prompt(prompt_obj, tok)
    log(f"prompt tokens: {len(prompt_ids)}")
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=args_cli.device)

    # ---- generate ----
    model.reset_cache()
    t0 = time.time()
    hashes = None
    if engram_hasher is not None:
        # hash on CPU (hasher buffers are CPU); move the small hash ids back
        hashes = engram_hasher(ids.cpu(), 0).to(args_cli.device)
    with torch.inference_mode():
        logits = model(ids, 0, engram_hashes=hashes)
    torch.npu.synchronize()
    t_prefill = time.time() - t0
    log(f"prefill done in {t_prefill:.1f}s")

    generated = []
    eos = {tok.eos_token_id, 1}
    cur = logits.argmax(-1).reshape(1, 1)
    generated.append(int(cur[0]))
    pos = len(prompt_ids)
    step_ts = []
    for step in range(args_cli.max_new_tokens - 1):
        if int(cur[0]) in eos:
            break
        if engram_hasher is not None:
            hashes = engram_hasher(cur.cpu(), pos).to(args_cli.device)
        t1 = time.time()
        with torch.inference_mode():
            logits = model(cur, pos, engram_hashes=hashes)
        torch.npu.synchronize()
        step_ts.append(time.time() - t1)
        cur = logits.argmax(-1).reshape(1, 1)
        generated.append(int(cur[0]))
        pos += 1
        if (step + 1) % 8 == 0:
            log(f"  decoded {step + 1} tokens, last tpot="
                f"{step_ts[-1] * 1000:.0f}ms")

    out_ids = torch.tensor([generated])
    text = tok.decode(out_ids[0], skip_special_tokens=True)
    tpot = (sum(step_ts) / len(step_ts) * 1000) if step_ts else 0
    log(f"generated {len(generated)} tokens, prefill={t_prefill:.1f}s, "
        f"mean tpot={tpot:.0f}ms")
    log("TEXT:\n" + text)

    os.makedirs(os.path.join(HERE, "..", "results", "b03"), exist_ok=True)
    with open(os.path.join(HERE, "..", "results", "b03", "real_run.json"), "w") as f:
        json.dump({"prompt": args_cli.prompt, "text": text,
                   "n_tokens": len(generated), "prefill_s": round(t_prefill, 2),
                   "tpot_ms": round(tpot, 1)}, f, ensure_ascii=False, indent=1)


class _RefArgsForEngram:
    """Adapter exposing the engram fields NgramHashState expects."""

    def __init__(self, d):
        self.engram_layer_ids = d.engram_layer_ids
        self.engram_max_ngram_size = d.engram_max_ngram_size
        self.engram_vocab_size = d.engram_vocab_size
        self.engram_n_heads = d.engram_n_heads
        self.engram_head_dim = d.engram_head_dim
        self.engram_num_embeddings = d.engram_num_embeddings
        self.engram_pad_id = d.engram_pad_id
        self.engram_compressed_vocab_size = d.engram_compressed_vocab_size
        self.max_batch_size = d.max_batch_size
        self.max_seq_len = d.max_seq_len


if __name__ == "__main__":
    main()
