#!/usr/bin/env python3
"""B01 — Qwen3.5-9B 单卡昇腾部署 + TTFT/TPOT 实测 (纯国产栈: CPU + Ascend NPU)。

任务 (whole.csv B01): Qwen3.5-9B 单卡部署, 测 TTFT。

栈: 复用 A09 已验证的 qwen3_5 加载法 — Qwen3_5TextModel + 外挂 lm_head + 手动
safetensors 加载 (绕开 Auto* lazy 加载)。环境(与 A09/主链同源, 已 probe 验证):
  source /root/work/env_vllm.sh
  export PYTHONPATH=/root/work/pydeps5        # transformers 5.20.2
  export ASCEND_RT_VISIBLE_DEVICES=0
  /root/work/venv_vllm/bin/python             # torch 2.5.1 + torch_npu
  (torch 2.5.1 下 `from transformers import Qwen3_5TextModel` 实测 OK)

测量:
  TTFT = prefill 前向时间 (整 prompt 一次前向 -> 首 token)。
  TPOT = 后续 decode 每 token 平均时间。
  多个输入长度 (默认 64/256/1024 tok) x 固定 decode (默认 32 tok)。
  每长度前 reset 峰值显存, 计时前后 torch.npu.synchronize()。

用法:
  # 结构自检 (少层, 快):  --keep-layers 4
  # 全量:
  python /root/work/b01_deploy_qwen35_9b.py --out /root/work/results_b01
"""
import argparse
import json
import os
import platform
import random
import sys
import time

import torch
import torch.nn as nn


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/root/work/models/Qwen3.5-9B")
    p.add_argument("--out", default="/root/work/results_b01")
    p.add_argument("--decode-tokens", type=int, default=32)
    p.add_argument("--prefill-lengths", default="64,256,1024",
                   help="逗号分隔的目标 prefill token 长度")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--keep-layers", type=int, default=0, help="0=全部层; >0 仅前 N 层(自检)")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ------------------------------------------------- TextLM = backbone + lm_head (同 A09)
class TextLM(nn.Module):
    def __init__(self, backbone, lm_head):
        super().__init__()
        self.backbone = backbone
        self.lm_head = lm_head

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                            past_key_values=past_key_values, use_cache=use_cache)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return self.lm_head(h), getattr(out, "past_key_values", None)


def attach_lm_head(model_dir, backbone, device, dtype):
    """Qwen3_5TextModel 无 lm_head — 从 ckpt 载入或共享 embed (tied)。同 A09。"""
    import glob
    from safetensors import safe_open
    cfg = backbone.config
    hidden = cfg.hidden_size
    tied = bool(getattr(cfg, "tie_word_embeddings", False))
    vocab = int(getattr(cfg, "vocab_size", 0)) or backbone.get_input_embeddings().weight.shape[0]
    lm = nn.Linear(hidden, vocab, bias=False).to(device)
    for prm in lm.parameters():
        prm.requires_grad_(False)
    if tied:
        with torch.no_grad():
            lm.weight.copy_(backbone.get_input_embeddings().weight)
        print("[lm_head] tied -> 共享 embed_tokens 权重")
        return lm
    hit = None
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path) as f:
            wm = json.load(f).get("weight_map", {})
        for k in wm:
            if k.endswith("lm_head.weight"):
                hit = (k, wm[k])
                break
    if hit is None:
        for fp in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
            with safe_open(fp, framework="pt") as f:
                for k in f.keys():
                    if k.endswith("lm_head.weight"):
                        hit = (k, os.path.basename(fp))
                        break
            if hit:
                break
    if hit is None:
        raise RuntimeError(f"ckpt 找不到 lm_head.weight 且 tie_word_embeddings=False ({model_dir})")
    k, fname = hit
    with safe_open(os.path.join(model_dir, fname), framework="pt") as f:
        w = f.get_tensor(k)
    with torch.no_grad():
        lm.weight.copy_(w.to(device=device, dtype=dtype))
    print(f"[lm_head] 从 {fname}:{k} 载入 shape={tuple(w.shape)}")
    return lm


def load_model(args, device, dtype):
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5TextModel
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    outer_cfg = AutoConfig.from_pretrained(args.model)
    text_cfg = outer_cfg.text_config if hasattr(outer_cfg, "text_config") else outer_cfg
    keep = args.keep_layers
    if keep and getattr(text_cfg, "num_hidden_layers", 0) > keep:
        text_cfg.num_hidden_layers = keep
        if getattr(text_cfg, "layer_types", None) is not None:
            text_cfg.layer_types = text_cfg.layer_types[:keep]
    text_cfg.use_cache = True  # 生成需要 cache
    t0 = time.time()
    try:
        backbone = Qwen3_5TextModel.from_pretrained(
            args.model, config=text_cfg, dtype=dtype, low_cpu_mem_usage=True,
            key_mapping={r"^model\.language_model\.": ""})
    except (TypeError, ValueError):
        backbone = Qwen3_5TextModel.from_pretrained(
            args.model, config=text_cfg, dtype=dtype, low_cpu_mem_usage=True)
    backbone = backbone.to(device)
    lm_head = attach_lm_head(args.model, backbone, device, dtype)
    model = TextLM(backbone, lm_head).to(device)
    load_s = round(time.time() - t0, 1)
    nparam = sum(p.numel() for p in backbone.parameters())
    print(f"[load] layers={len(backbone.layers)} "
          f"vocab={backbone.get_input_embeddings().weight.shape[0]} "
          f"params={nparam:,} load_s={load_s}", flush=True)
    return model, tok, load_s, nparam


def make_sync(use_npu):
    if use_npu:
        def sync():
            torch.npu.synchronize()
        return sync

    def sync():
        pass
    return sync


def make_prompt(tok, target_len, seed=42):
    """构造约 target_len token 的中文 prompt (重复基文本后截断)。"""
    base = ("人工智能是计算机科学的一个分支，致力于创建能够模拟人类智能的系统。"
            "昇腾NPU是华为自主研发的AI处理器，支持大模型训练与推理。")
    ids = []
    rnd = random.Random(seed)
    while len(ids) < target_len:
        enc = tok.encode(base, add_special_tokens=False)
        if not enc:
            enc = [tok.eos_token_id or 1]
        ids.extend(enc)
    return ids[:target_len]


def measure(model, tok, args, device, use_npu):
    from transformers import DynamicCache
    sync = make_sync(use_npu)
    results = []
    lengths = [int(x) for x in args.prefill_lengths.split(",") if x.strip()]
    eos = tok.eos_token_id if tok.eos_token_id is not None else 1
    for L in lengths:
        if use_npu:
            torch_npu.npu.reset_peak_memory_stats()
        ids = make_prompt(tok, L, args.seed)
        input_ids = torch.tensor([ids], device=device, dtype=torch.long)
        n_in = input_ids.shape[1]
        # warmup (首次前向含 TBE 编译/分配器开销)
        for _ in range(max(0, args.warmup)):
            with torch.no_grad():
                wc = DynamicCache(config=model.backbone.config)
                model.backbone(input_ids=input_ids, past_key_values=wc, use_cache=True)
            sync()
        # ---- TTFT: prefill 前向 ----
        with torch.no_grad():
            cache = DynamicCache(config=model.backbone.config)
            sync()
            t0 = time.time()
            out = model.backbone(input_ids=input_ids, past_key_values=cache, use_cache=True)
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            nxt = int(model.lm_head(h[:, -1]).argmax(-1).item())
            sync()
            ttft = time.time() - t0
        # ---- decode: TPOT ----
        generated, dec_times = [], []
        cur = torch.tensor([[nxt]], device=device, dtype=torch.long)
        for _ in range(args.decode_tokens):
            if nxt == eos:
                break
            with torch.no_grad():
                sync()
                t1 = time.time()
                out = model.backbone(input_ids=cur, past_key_values=cache, use_cache=True)
                h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                nxt = int(model.lm_head(h[:, -1]).argmax(-1).item())
                sync()
                dec_times.append(time.time() - t1)
            generated.append(nxt)
            cur = torch.tensor([[nxt]], device=device, dtype=torch.long)
        tpot_ms = round(sum(dec_times) / len(dec_times) * 1000, 2) if dec_times else None
        decode_tps = round(1000.0 / tpot_ms, 2) if tpot_ms else None
        peak = None
        if use_npu:
            peak = round(torch_npu.npu.max_memory_allocated() / 1e9, 2)
        text = tok.decode(generated, skip_special_tokens=True) if generated else ""
        rec = {
            "prefill_tokens": n_in,
            "ttft_s": round(ttft, 4),
            "prefill_tok_per_s": round(n_in / ttft, 2) if ttft else None,
            "decode_tokens": len(generated),
            "tpot_ms": tpot_ms,
            "decode_tok_per_s": decode_tps,
            "peak_alloc_GB": peak,
            "gen_preview": text[:80],
        }
        results.append(rec)
        print(f"[bench] prefill={n_in}tok TTFT={ttft:.3f}s "
              f"({rec['prefill_tok_per_s']}tok/s) TPOT={tpot_ms}ms "
              f"decode={decode_tps}tok/s peak={peak}GB gen={text[:40]!r}", flush=True)
    return results


def collect_cpu():
    info = {"machine": platform.machine(), "processor": platform.processor(),
            "python": platform.python_version()}
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                low = line.lower()
                if low.startswith(("model name", "cpu part", "cpu implement")):
                    info[line.split(":")[0].strip()] = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    return info


def main():
    global torch_npu
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    use_npu = torch.npu.is_available() and not args.cpu
    device = torch.device("npu:0" if use_npu else "cpu")
    torch_npu = None
    if use_npu:
        import torch_npu  # noqa: F401
        torch_npu = sys.modules["torch_npu"]
        torch.npu.manual_seed(args.seed)
    dtype = torch.bfloat16 if use_npu else torch.float32
    cpu = collect_cpu()
    print(f"[env] device={device} dtype={dtype} torch={torch.__version__} cpu={cpu}", flush=True)
    model, tok, load_s, nparam = load_model(args, device, dtype)
    results = measure(model, tok, args, device, use_npu)
    res = {
        "task": "B01", "model": args.model, "model_type": "qwen3_5",
        "device": str(device), "dtype": str(dtype), "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "cpu": cpu, "params": nparam, "load_s": load_s,
        "keep_layers": args.keep_layers, "decode_tokens": args.decode_tokens,
        "results": results,
    }
    out_path = os.path.join(args.out, "b01_qwen35_9b.json")
    with open(out_path, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"[save] -> {out_path}")
    # 汇总
    print("\n=== B01 汇总 (Qwen3.5-9B 单卡昇腾) ===")
    print(f"{'prefill_tok':>12} {'TTFT(s)':>9} {'TTFT tok/s':>11} {'TPOT(ms)':>9} "
          f"{'decode tok/s':>13} {'peak(GB)':>9}")
    for r in results:
        print(f"{r['prefill_tokens']:>12} {r['ttft_s']:>9.3f} "
              f"{(r['prefill_tok_per_s'] or 0):>11.1f} {(r['tpot_ms'] or 0):>9.2f} "
              f"{(r['decode_tok_per_s'] or 0):>13.2f} {(r['peak_alloc_GB'] or 0):>9.2f}")
    print("B01-DONE")


if __name__ == "__main__":
    main()