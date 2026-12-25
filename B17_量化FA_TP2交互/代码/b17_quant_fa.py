"""B17: quantized-attention accuracy/performance interaction under TP=2 (Qwen3-8B).

Variants: {bf16, w8a8} x {tp1, tp2}. For each variant runs a fixed eval prompt
set with greedy decoding and records TTFT/TPOT/tokens. Cross-variant metrics:
token agreement vs the bf16-tp1 reference, plus a weight-scale analysis showing
how TP sharding changes per-channel calibration for the row-parallel-linear
layers (o_proj / down_proj), where the amax is taken over a column subset.

Usage:
  python scripts/b17_quant_fa.py --variant w8a8 --tp 2
  (run all four variants; compare afterwards with --compare)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch_npu

from lab.bench import save_json, torch_mem
from lab.model import Qwen3Model

MODEL = "/root/work/models/Qwen3-8B"
OUT_DIR = "/root/work/ascend-lab/results/b17"

EVAL_PROMPTS = [
    "用一句话介绍昇腾910B2处理器。",
    "What is the capital of France? Answer in one word.",
    "解释一下什么是KV Cache，以及它为什么能加速推理。",
    "Write a Python function to compute the Fibonacci sequence iteratively.",
    "列表计算 17*23 的结果，直接给答案。",
    "Explain the difference between prefill and decode phases in LLM inference.",
    "把下面这句话翻译成英文：今天天气很好，适合做实验。",
    "What are the main challenges of serving 100B+ parameter models on limited hardware?",
    "简述Transformer中多头注意力的作用。",
    "Compute: (123 + 456) * 7 =",
    "Name three scheduling strategies used in LLM inference engines.",
    "写一首关于人工智能的五言绝句。",
    "Describe how tensor parallelism splits a linear layer.",
    "什么是FlashAttention？它解决了什么问题？",
    "If 3x + 5 = 20, what is x?",
    "Compare int8 and bf16 quantization for LLM inference.",
    "解释RoPE位置编码的核心思想。",
    "List the steps to convert a HF model to safetensors.",
    "用Python写一个快速排序。",
    "What is context parallelism and when is it useful?",
]


def run_variant(args):
    tp = args.tp
    if tp > 1:
        import torch.distributed as dist
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        torch.npu.set_device(rank)
        dist.init_process_group("hccl", rank=rank, world_size=world)
    else:
        rank = 0
    device = f"npu:{rank}"
    quant = args.variant == "w8a8"
    m = Qwen3Model(MODEL, device, tp_size=tp, tp_rank=rank,
                   quant_linear=quant, verbose=(rank == 0))
    m.alloc_kv_cache(2048, batch=1)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    results = []
    for pi, prompt in enumerate(EVAL_PROMPTS):
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                      add_generation_prompt=True, tokenize=True)
        x = torch.tensor(ids, dtype=torch.long, device=device)
        m.reset_cache()
        t0 = time.perf_counter()
        logits = m.prefill(x)
        torch.npu.synchronize()
        ttft = time.perf_counter() - t0
        next_tok = logits.argmax(-1).reshape(-1)
        toks = [int(next_tok[0])]
        step_times = []
        for _ in range(args.out_tokens - 1):
            td = time.perf_counter()
            logits = m.decode(next_tok)
            torch.npu.synchronize()
            step_times.append(time.perf_counter() - td)
            next_tok = logits.argmax(-1).reshape(-1)
            toks.append(int(next_tok[0]))
        tpot = sum(step_times) / len(step_times)
        if rank == 0:
            results.append(dict(prompt=prompt, tokens=toks,
                                ttft_s=round(ttft, 4),
                                tpot_ms=round(tpot * 1000, 2)))
            print(f"[{args.variant}-tp{tp}] p{pi} ttft={ttft*1000:.0f}ms "
                  f"tpot={tpot*1000:.1f}ms", flush=True)
    if rank == 0:
        save_json(os.path.join(OUT_DIR, f"{args.variant}_tp{tp}.json"),
                  dict(variant=args.variant, tp=tp, out_tokens=args.out_tokens,
                       mem=torch_mem(), results=results))
    if tp > 1:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()


def analyze_scale_shift():
    """Compare per-channel weight scales: full model vs TP=2 column-sharded
    for o_proj/down_proj (amax over a subset of input columns)."""
    import glob
    from safetensors import safe_open
    idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))
    wmap = idx["weight_map"]
    rows = []
    for name in sorted(wmap):
        if not (name.endswith("o_proj.weight") or name.endswith("down_proj.weight")):
            continue
        if ".layers.0." not in name and ".layers.17." not in name and ".layers.35." not in name:
            continue
        with safe_open(os.path.join(MODEL, wmap[name]), framework="pt") as sf:
            w = sf.get_tensor(name).float()  # [out, in]
        full = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
        half_in = w.shape[1] // 2
        s0 = (w[:, :half_in].abs().amax(dim=1) / 127.0).clamp(min=1e-8)
        s1 = (w[:, half_in:].abs().amax(dim=1) / 127.0).clamp(min=1e-8)
        ratio = torch.stack([s0, s1]) / full.unsqueeze(0)  # [2, out]
        rows.append(dict(name=name, shape=list(w.shape),
                         scale_ratio_min=ratio.min().item(),
                         scale_ratio_mean=ratio.mean().item(),
                         n_rows_shrunk=int((ratio < 0.999).any(dim=0).sum().item()),
                         n_rows=w.shape[0]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["bf16", "w8a8"])
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--out-tokens", type=int, default=64)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--scales", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.scales:
        save_json(os.path.join(OUT_DIR, "scale_shift.json"), analyze_scale_shift())
        print("scale analysis saved", flush=True)
        return
    if args.compare:
        compare()
        return
    run_variant(args)


def compare():
    import glob
    data = {}
    for f in glob.glob(os.path.join(OUT_DIR, "*_tp*.json")):
        d = json.load(open(f))
        data[f"{d['variant']}_tp{d['tp']}"] = d
    if "bf16_tp1" not in data:
        print("need bf16_tp1 reference first", flush=True)
        return
    ref = data["bf16_tp1"]["results"]
    out = {}
    for name, d in data.items():
        agree = []
        first_div = []
        for r_ref, r in zip(ref, d["results"]):
            n = len(r_ref["tokens"])
            a = 0
            fd = n
            for i, (ta, tb) in enumerate(zip(r_ref["tokens"], r["tokens"])):
                if ta == tb:
                    a += 1
                else:
                    fd = i
                    break
            agree.append(a / n)
            first_div.append(fd)
        ttfts = sorted((r.get("ttft_ms", r["ttft_s"] * 1000) for r in d["results"]))
        out[name] = dict(
            mean_token_agreement=round(sum(agree) / len(agree), 4),
            mean_first_divergence=round(sum(first_div) / len(first_div), 1),
            median_tpot_ms=sorted(r["tpot_ms"] for r in d["results"])[len(ref) // 2],
            median_ttft_ms=round(ttfts[len(ref) // 2], 1))
    save_json(os.path.join(OUT_DIR, "comparison.json"), out)
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
