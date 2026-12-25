#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A08: Kaggle Name-That-LLM — 18-class LLM text-attribution classification.
Ascend 910B2 (NPU) port of the baseline notebook
`qwen35_4b_split_classifier_tutorial.ipynb` (ref/kaggle-name-that-llm).

Baseline architecture (ported faithfully):
  - Qwen3.5-4B backbone, PHYSICALLY TRUNCATED to first `keep_layers` (default 24)
    layers (3:1 hybrid attention: linear_attn + full self_attn), lm_head and the
    multimodal wrapper stripped -> Qwen3_5TextModel via text_config + key_mapping.
  - LoRA on linear_attn (in_proj_qkv/z/b/a, out_proj) + self_attn (q/k/v/o_proj)
    + MLP (gate/up/down_proj); base frozen (bf16), LoRA fp32.
    HAND-ROLLED LoRA (no peft): conda peft 0.4.0 is tf4-era; avoids the
    peft<->tf5 version matrix and environment drift.
  - SplitQwenClassifier: tap layers [2,4,6,8,12,16,20,24] from one forward with
    output_hidden_states=True -> body_mean pooling (excl PAD/specials) -> per-layer
    LayerNorm(H) -> concat [B, 8*H] -> Dropout -> Linear(8*H, 18).
  - Differentiated LR: LoRA 1e-4, head+norms 1e-3; AdamW; cosine+warmup; grad accum.
  - Data: v2.csv (2286 = 127 prompts x 18 models, balanced); split BY PROMPT_ID
    (leak-proof: same prompt's 18 answers never straddle train/val).
  - Metric: balanced accuracy (official competition metric) + macro-F1 + CE.
  - Save (lightweight): lora_adapter.safetensors + heads.safetensors + metrics.json.

NPU adaptations vs the CUDA notebook:
  - device npu:0; compute dtype bf16 (notebook: fp16 on T4); no autocast needed
    (backbone already bf16; LoRA/head branches computed in fp32 then cast).
  - hand-written balanced-accuracy / macro-F1 (no sklearn dependency).
  - torch.npu.manual_seed / empty_cache instead of cuda equivalents.

Run (server, validated round8 2026-12-23 — venv stack REQUIRED):
  # venv_vllm = py3.11 + torch 2.5.1 + torch_npu 2.5.1.post1 (DTensor/_StridedShard/
  # torch.accelerator all present); pydeps5 = transformers 5.20.2 (abi3 binaries OK on 3.11).
  # conda cm-model (torch 2.4.0) CANNOT run tf5: sharding_utils needs torch>=2.5 DTensor.
  source /root/work/env.sh; export PYTHONPATH=/root/work/pydeps5
  ASCEND_RT_VISIBLE_DEVICES=0 /root/work/venv_vllm/bin/python \
      a08_train_npu.py --model /root/work/models/Qwen3.5-4B \
      --csv /root/work/a08_data/v2.csv --out /root/work/results_a08/run_main
  Structural dry-run (tiny random config, no weights, seconds):
      ... a08_train_npu.py --dry --out /tmp/a08_dry
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------- args
def parse_args():
    p = argparse.ArgumentParser(description="A08 Name-That-LLM classifier (Ascend NPU)")
    p.add_argument("--model", default="/root/work/models/Qwen3.5-4B")
    p.add_argument("--csv", default="/root/work/a08_data/v2.csv")
    p.add_argument("--out", default="/root/work/results_a08/run_main")
    p.add_argument("--keep_layers", type=int, default=24,
                   help="physically truncate backbone to first N layers (baseline 24/32)")
    p.add_argument("--tap", default="2,4,6,8,12,16,20,24",
                   help="comma-separated hidden-state tap layers (baseline)")
    p.add_argument("--seqlen", type=int, default=447,
                   help="max body tokens (notebook: 256 tutorial / 447 competition)")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--head_dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--lr_adapter", type=float, default=1e-4)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--max_samples", type=int, default=0, help="0 = all (quick tests: 64)")
    p.add_argument("--dry", action="store_true",
                   help="tiny random-config structural run (no pretrained weights)")
    return p.parse_args()


# ----------------------------------------------------------------- metrics (no sklearn)
def balanced_accuracy(y_true, y_pred, K):
    recalls = []
    for c in range(K):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        if tp + fn > 0:
            recalls.append(tp / (tp + fn))
    return float(np.mean(recalls)) if recalls else 0.0


def macro_f1(y_true, y_pred, K):
    f1s = []
    for c in range(K):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if tp + fp > 0 else 0.0
        rec = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0)
    return float(np.mean(f1s))


def confusion(y_true, y_pred, K):
    cm = [[0] * K for _ in range(K)]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    return cm


# ----------------------------------------------------------------- data
def load_dataset(args, tokenizer):
    import pandas as pd
    df = pd.read_csv(args.csv)
    need = {"prompt_id", "model", "text"}
    assert need.issubset(df.columns), f"csv needs {need}, got {list(df.columns)}"
    if args.max_samples:
        # keep the 18-model balance: take first N//18 per prompt group
        per = max(1, args.max_samples // 18)
        df = (df.groupby("prompt_id", group_keys=False).apply(lambda g: g.head(per))
              if hasattr(df, "groupby") else df)
        df = df.reset_index(drop=True)
    labels = sorted(df["model"].unique().tolist())
    cls2id = {m: i for i, m in enumerate(labels)}
    df["label"] = df["model"].map(cls2id)

    # leak-proof split BY PROMPT_ID (same prompt's answers stay together)
    groups = sorted(df["prompt_id"].unique().tolist())
    rng = random.Random(args.seed)
    rng.shuffle(groups)
    n_val = max(1, int(len(groups) * args.val_frac))
    val_groups = set(groups[:n_val])
    is_val = df["prompt_id"].isin(val_groups)
    tr = df[~is_val].reset_index(drop=True)
    va = df[is_val].reset_index(drop=True)
    print(f"[data] rows={len(df)} prompts={len(groups)} (val={n_val}) "
          f"train={len(tr)} val={len(va)} classes={len(labels)}")
    return tr, va, labels, cls2id


def encode_split(df, tokenizer, seqlen, device):
    """Tokenize (right-pad, truncation) -> tensors. body_mask excludes specials."""
    special = set(tokenizer.all_special_ids or [])
    if tokenizer.pad_token_id is not None:
        special.add(tokenizer.pad_token_id)
    ids, masks, body = [], [], []
    for t in df["text"].astype(str).tolist():
        enc = tokenizer(t, truncation=True, max_length=seqlen, add_special_tokens=False)
        row = enc["input_ids"]
        bm = [0 if i in special else 1 for i in row]
        ids.append(row); body.append(bm)
    max_len = max(len(r) for r in ids)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids, attention_mask, body_mask = [], [], []
    for row, bm in zip(ids, body):
        n = max_len - len(row)
        input_ids.append(row + [pad_id] * n)
        attention_mask.append([1] * len(row) + [0] * n)
        body_mask.append(bm + [0] * n)
    y = df["label"].to_list()
    conv = lambda xs: torch.tensor(xs, dtype=torch.long, device=device)
    return (conv(input_ids), conv(attention_mask), conv(body_mask),
            torch.tensor(y, dtype=torch.long, device=device))


def iter_batches(n, batch_size, shuffle, seed=0):
    idx = list(range(n))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for s in range(0, n, batch_size):
        yield idx[s:s + batch_size]


# ----------------------------------------------------------------- hand-rolled LoRA
class LoRALinear(nn.Module):
    """base (frozen, bf16) + fp32 low-rank branch: y = base(x) + scale * x A^T B^T."""

    def __init__(self, base: nn.Linear, r: int, alpha: int, dropout: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        in_f, out_f = base.in_features, base.out_features
        self.r, self.scale = r, alpha / r
        A = torch.empty(r, in_f, dtype=torch.float32)
        nn.init.kaiming_uniform_(A, a=math.sqrt(5))
        self.lora_A = nn.Parameter(A)
        self.lora_B = nn.Parameter(torch.zeros(out_f, r, dtype=torch.float32))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = self.base(x)
        dx = F.linear(F.linear(self.drop(x.float()), self.lora_A), self.lora_B)
        return out + (dx * self.scale).to(out.dtype)


def find_and_wrap_lora(backbone, r, alpha, dropout):
    """Baseline find_lora_targets: per-layer linear_attn/self_attn projections + MLP."""
    n_wrapped = 0
    for layer in backbone.layers:
        if hasattr(layer, "linear_attn"):
            attn, proj = layer.linear_attn, ["in_proj_qkv", "in_proj_z", "in_proj_b",
                                             "in_proj_a", "out_proj"]
        else:
            attn, proj = layer.self_attn, ["q_proj", "k_proj", "v_proj", "o_proj"]
        for block, names in ((attn, proj),
                             (layer.mlp, ["gate_proj", "up_proj", "down_proj"])):
            for name in names:
                sub = getattr(block, name, None)
                if isinstance(sub, nn.Linear):
                    setattr(block, name, LoRALinear(sub, r, alpha, dropout))
                    n_wrapped += 1
    trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    total = sum(p.numel() for p in backbone.parameters())
    print(f"[lora] wrapped={n_wrapped} trainable={trainable:,} / total={total:,} "
          f"({100.0 * trainable / total:.3f}%)")
    return trainable


# ----------------------------------------------------------------- classifier head
class SplitQwenClassifier(nn.Module):
    """Multi-tap feature pyramid + linear classification head (baseline Step 4)."""

    def __init__(self, backbone, tap_layers, num_classes, head_dropout=0.1):
        super().__init__()
        self.backbone = backbone
        self.tap_layers = list(tap_layers)
        h = backbone.config.hidden_size
        self.norms = nn.ModuleList([nn.LayerNorm(h) for _ in self.tap_layers])
        self.drop = nn.Dropout(head_dropout)
        self.head = nn.Linear(h * len(self.tap_layers), num_classes)

    def extract_hidden(self, input_ids, attention_mask):
        hs = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                           output_hidden_states=True, use_cache=False).hidden_states
        return hs  # tuple len = n_layers + 1

    def forward(self, input_ids, attention_mask, body_mask):
        hs = self.extract_hidden(input_ids, attention_mask)
        m = body_mask.unsqueeze(-1).to(torch.float32)          # [B, L, 1]
        denom = m.sum(dim=1).clamp(min=1.0)                    # [B, 1]
        pooled = [norm((hs[l].to(m.device).float() * m).sum(dim=1) / denom)
                  for l, norm in zip(self.tap_layers, self.norms)]
        z = torch.cat(pooled, dim=-1)                          # [B, taps*H]
        return self.head(self.drop(z))


# ----------------------------------------------------------------- dry-run config
def tiny_backbone(device, dtype):
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
    keep = 8
    layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                   for i in range(keep)]
    cfg = Qwen3_5TextConfig(
        vocab_size=512, hidden_size=64, intermediate_size=128,
        num_hidden_layers=keep, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
        layer_types=layer_types, use_cache=False)
    return Qwen3_5TextModel(cfg).to(device, dtype)


class TinyTokenizer:
    """Whitespace tokenizer for --dry structural runs (no network, no weights)."""

    def __init__(self, texts):
        vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
        for t in texts:
            for w in str(t).split():
                vocab.setdefault(w, len(vocab))
        self.vocab = vocab
        self.pad_token_id, self.eos_token_id = 0, 1
        self.all_special_ids = [0, 1]

    def __call__(self, t, truncation=True, max_length=512, add_special_tokens=False):
        row = [self.vocab.get(w, 2) for w in str(t).split()[:max_length]]
        return {"input_ids": row}


# ----------------------------------------------------------------- real backbone load
def load_real_backbone(args, device, dtype):
    from transformers import AutoConfig, AutoTokenizer
    from transformers import Qwen3_5TextModel
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    outer_cfg = AutoConfig.from_pretrained(args.model)
    keep = args.keep_layers
    if getattr(outer_cfg, "model_type", "") == "qwen3_5" and hasattr(outer_cfg, "text_config"):
        text_cfg = outer_cfg.text_config
        orig_layers = text_cfg.num_hidden_layers
        text_cfg.num_hidden_layers = keep
        text_cfg.use_cache = False
        if getattr(text_cfg, "layer_types", None) is not None:
            text_cfg.layer_types = text_cfg.layer_types[:keep]
        try:
            backbone, load_info = Qwen3_5TextModel.from_pretrained(
                args.model, config=text_cfg, dtype=dtype, low_cpu_mem_usage=True,
                key_mapping={r"^model\.language_model\.": ""}, output_loading_info=True)
        except (TypeError, ValueError) as e:
            print(f"[load] key_mapping kwarg unsupported ({e}); retrying without it")
            backbone, load_info = Qwen3_5TextModel.from_pretrained(
                args.model, config=text_cfg, dtype=dtype, low_cpu_mem_usage=True,
                output_loading_info=True)
    else:  # generic decoder-only fallback (Qwen3 / Qwen2.5 / ...)
        from transformers import AutoModel
        outer_cfg.num_hidden_layers = keep
        outer_cfg.use_cache = False
        if getattr(outer_cfg, "layer_types", None) is not None:
            outer_cfg.layer_types = outer_cfg.layer_types[:keep]
        backbone = AutoModel.from_pretrained(args.model, config=outer_cfg, dtype=dtype,
                                             low_cpu_mem_usage=True)
        load_info = None
        orig_layers = keep
    if load_info is not None:
        for k in ("missing_keys", "mismatched_keys", "error_msgs"):
            if load_info.get(k):
                raise RuntimeError(f"incomplete weight load ({k}): {load_info[k][:5]}")
    backbone = backbone.to(device)
    print(f"[load] truncated {orig_layers}->{keep} layers, lm_head stripped; "
          f"params={sum(p.numel() for p in backbone.parameters()):,}")
    return backbone, tok


# ----------------------------------------------------------------- main
def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    use_npu = torch.npu.is_available()
    device = torch.device("npu:0" if use_npu else "cpu")
    if use_npu:
        import torch_npu  # noqa: F401  (registers npu backend)
        torch.npu.manual_seed(args.seed)
    dtype = torch.bfloat16 if use_npu else torch.float32
    print(f"[env] device={device} dtype={dtype} torch={torch.__version__}")

    t_start = time.time()
    # ---- data
    if args.dry:
        import pandas as pd
        texts = ["the golden record spins in the void bearing pulses of dust",
                 "in principle attention governs the asymptotic trade-off between speed",
                 "garbage collection trade-offs are fundamentally about pause times"] * 24
        df_demo = pd.DataFrame({
            "prompt_id": [f"p{i % 6:02d}" for i in range(len(texts))],
            "model": [f"m{i % 4}" for i in range(len(texts))],
            "text": texts})
        tok = TinyTokenizer(texts)
        df_demo["label"] = df_demo["model"].map({f"m{i}": i for i in range(4)})
        tr, va = df_demo[df_demo.prompt_id.map(lambda p: int(p[1:]) % 4 != 0)].reset_index(drop=True), \
                 df_demo[df_demo.prompt_id.map(lambda p: int(p[1:]) % 4 == 0)].reset_index(drop=True)
        labels = ["m0", "m1", "m2", "m3"]
        backbone = tiny_backbone(device, dtype)
        K = 4
        taps = [1, 2, 4, 6, 8]
    else:
        from transformers import AutoTokenizer  # noqa: F401
        backbone, tok = load_real_backbone(args, device, dtype)
        tr, va, labels, _ = load_dataset(args, tok)
        K = len(labels)
        taps = [int(x) for x in args.tap.split(",")]
        assert max(taps) <= args.keep_layers, "tap layer beyond kept layers"

    # ---- LoRA + classifier
    find_and_wrap_lora(backbone, args.lora_r, args.lora_alpha, args.lora_dropout)
    clf = SplitQwenClassifier(backbone, taps, K, args.head_dropout).to(device)
    # head + norms in fp32 (trainable); backbone stays bf16
    clf.norms.to(dtype=torch.float32)
    clf.head.to(dtype=torch.float32)

    lora_params = [p for n, p in clf.named_parameters()
                   if p.requires_grad and ("lora_A" in n or "lora_B" in n)]
    head_params = list(clf.norms.parameters()) + list(clf.head.parameters())
    print(f"[params] lora={sum(p.numel() for p in lora_params):,} "
          f"head+norms={sum(p.numel() for p in head_params):,}")

    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": args.lr_adapter},
         {"params": head_params, "lr": args.lr_head}],
        weight_decay=args.weight_decay)

    # ---- encode data
    tr_ids, tr_am, tr_bm, tr_y = encode_split(tr, tok, args.seqlen, device)
    va_ids, va_am, va_bm, va_y = encode_split(va, tok, args.seqlen, device)
    n_tr = len(tr_ids)

    steps_per_epoch = max(1, math.ceil(n_tr / (args.batch_size * args.grad_accum)))
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(0.1 * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # ---- train / eval loops
    def evaluate():
        clf.eval()
        preds, ys = [], []
        ce_sum, n_batch = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(va_ids), args.batch_size):
                sl = slice(s, s + args.batch_size)
                logits = clf(va_ids[sl], va_am[sl], va_bm[sl])
                ce = F.cross_entropy(logits.float(), va_y[sl], reduction="sum")
                ce_sum += ce.item(); n_batch += len(va_y[sl])
                preds.append(logits.argmax(-1).cpu().numpy())
                ys.append(va_y[sl].cpu().numpy())
        preds = np.concatenate(preds); ys = np.concatenate(ys)
        clf.train()
        return {"balanced_acc": balanced_accuracy(ys.tolist(), preds.tolist(), K),
                "macro_f1": macro_f1(ys.tolist(), preds.tolist(), K),
                "ce": ce_sum / max(1, n_batch),
                "correct": int((preds == ys).sum()), "total": int(len(ys)),
                "preds": preds.tolist(), "ys": ys.tolist()}

    history = []
    best = {"balanced_acc": -1.0}
    gstep = 0
    for ep in range(args.epochs):
        clf.train()
        opt.zero_grad(set_to_none=True)
        ep_loss, ep_ntok, t0 = 0.0, 0, time.time()
        order = list(range(n_tr))
        random.Random(args.seed + ep).shuffle(order)
        micro = 0
        for bi, s in enumerate(range(0, n_tr, args.batch_size)):
            idx = order[s:s + args.batch_size]
            ix = torch.tensor(idx, device=device)
            logits = clf(tr_ids[ix], tr_am[ix], tr_bm[ix])
            loss = F.cross_entropy(logits.float(), tr_y[ix])
            (loss / args.grad_accum).backward()
            ep_loss += loss.item() * len(idx)
            ep_ntok += int(tr_bm[ix].sum().item())
            micro += 1
            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for g in opt.param_groups for p in g["params"]], 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                gstep += 1
        dt = time.time() - t0
        val = evaluate()
        rec = {"epoch": ep + 1, "train_loss": ep_loss / max(1, n_tr),
               "val_balanced_acc": val["balanced_acc"], "val_macro_f1": val["macro_f1"],
               "val_ce": val["ce"], "val_correct": f"{val['correct']}/{val['total']}",
               "epoch_s": round(dt, 1),
               "tok_s": round(ep_ntok / max(dt, 1e-9), 1)}
        history.append(rec)
        print(f"[epoch {ep + 1}/{args.epochs}] train_loss={rec['train_loss']:.4f} "
              f"val_BA={val['balanced_acc']:.4f} val_F1={val['macro_f1']:.4f} "
              f"val_CE={val['ce']:.4f} ({val['correct']}/{val['total']}) "
              f"{dt:.1f}s {rec['tok_s']} tok/s", flush=True)
        if val["balanced_acc"] > best["balanced_acc"]:
            best = {"epoch": ep + 1, "balanced_acc": val["balanced_acc"],
                    "macro_f1": val["macro_f1"], "ce": val["ce"],
                    "correct": val["correct"], "total": val["total"],
                    "confusion": confusion(val["ys"], val["preds"], K)}
            # save best (lightweight): LoRA adapter + heads
            adapter = {k: v.detach().cpu() for k, v in clf.state_dict().items()
                       if "lora_A" in k or "lora_B" in k}
            heads = {k: v.detach().cpu() for k, v in clf.state_dict().items()
                     if k.startswith("norms.") or k.startswith("head.")}
            from safetensors.torch import save_file
            save_file({k: v.contiguous() for k, v in adapter.items()},
                      os.path.join(args.out, "lora_adapter.safetensors"))
            save_file({k: v.contiguous() for k, v in heads.items()},
                      os.path.join(args.out, "heads.safetensors"))
            print(f"[save] new best BA={best['balanced_acc']:.4f} -> adapter+heads saved")

    # ---- metrics dump
    peak = 0.0
    if use_npu:
        try:
            peak = torch_npu.npu.max_memory_allocated() / 1e9
        except Exception:
            pass
    metrics = {
        "tag": os.path.basename(args.out), "model": args.model, "dry": args.dry,
        "keep_layers": args.keep_layers, "tap_layers": taps, "seqlen": args.seqlen,
        "lora_r": args.lora_r, "lora_alpha": args.lora_alpha,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "grad_accum": args.grad_accum, "lr_adapter": args.lr_adapter,
        "lr_head": args.lr_head, "seed": args.seed,
        "n_train": int(n_tr), "n_val": int(len(va_ids)), "n_classes": K,
        "labels": labels, "history": history, "best": best,
        "train_s": round(time.time() - t_start, 1),
        "peak_alloc_GB": round(peak, 2),
        "device": str(device), "dtype": str(dtype),
        "torch": torch.__version__,
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1)
    print(f"[done] best_BA={best['balanced_acc']:.4f} best_F1={best.get('macro_f1', 0):.4f} "
          f"peak={peak:.2f}GB total={metrics['train_s']}s -> {args.out}/metrics.json")
    print("A08-DONE")


if __name__ == "__main__":
    main()