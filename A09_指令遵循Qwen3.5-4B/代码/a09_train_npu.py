#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A09 — 指令遵循 SFT/DPO on Qwen3.5-4B (tf5-on-Ascend, 手写 LoRA, 无 peft).

任务 (whole.csv A09): Qwen3.5-4B 指令遵循 SFT/DPO — 未见约束类型泛化。
  Stage1 SFT   : 仅在可见 6 类约束数据上 SFT (CE 只回传回答段)。
  Stage2 DPO   : 规则化违规对 (chosen 合规 / rejected 违规), β 可配;
                 参考模型 = disable LoRA 的同一份权重 (免第二份模型)。
  Benchmark    : 600 条 (可见 360 + 未见 240, 措辞/参数与训练不同源),
                 base / +SFT / +SFT+DPO 三档贪心生成, a09_dataset.verify_all
                 判合规 → 分类型/分族/可见-未见合规率 + 泛化 gap。

栈: 与 a08_train_npu.py 同源 — venv_tf5 (transformers 5.x, torch 2.5.1,
    torch_npu), 模型 = Qwen3_5TextModel + 外挂 lm_head (绕开 Auto* lazy
    导入失败); LoRA = 手写 fp32 低秩支路 (r16 α32, 注入全部 linear 层)。

用法 (服务器):
  bash /root/work/env_vllm.sh && source /root/work/env.sh   # tf5 + CANN
  python /root/work/a09_train_npu.py --dry --out /tmp/a09_dry   # 结构自检
  python /root/work/a09_train_npu.py --stage full \
      --model /root/work/models/Qwen3.5-4B --out /root/work/results_a09
"""
import argparse
import contextlib
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
try:
    from a09_dataset import verify_all, constraint_desc
except Exception:  # 允许从任意 cwd 运行 (数据目录旁)
    sys.path.insert(0, "/root/work")
    from a09_dataset import verify_all, constraint_desc

VISIBLE = ["max_chars", "json_format", "include_kw", "exclude_kw", "lang_zh", "numbered_list"]
HELDOUT = ["min_chars", "n_paragraphs", "startswith", "no_punct"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/root/work/models/Qwen3.5-4B")
    p.add_argument("--out", default="/root/work/results_a09")
    p.add_argument("--stage", default="full", choices=["sft", "dpo", "full", "bench"])
    p.add_argument("--sft-file", default="/root/work/a09_data/sft.jsonl")
    p.add_argument("--dpo-file", default="/root/work/a09_data/dpo.jsonl")
    p.add_argument("--bench-file", default="/root/work/a09_data/bench.jsonl")
    # 结构
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--keep-layers", type=int, default=0, help="0=全部层")
    # Stage1 SFT
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-adapter", type=float, default=1e-4)
    p.add_argument("--seqlen", type=int, default=512)
    # Stage2 DPO
    p.add_argument("--dpo-epochs", type=int, default=1)
    p.add_argument("--dpo-batch-size", type=int, default=2)
    p.add_argument("--dpo-grad-accum", type=int, default=4)
    p.add_argument("--dpo-lr", type=float, default=5e-5)
    p.add_argument("--dpo-beta", type=float, default=0.1)
    # Benchmark
    p.add_argument("--bench-max-new", type=int, default=256)
    p.add_argument("--bench-limit", type=int, default=0, help="0=全部 600")
    p.add_argument("--bench-seed", type=int, default=0)
    # 其它
    p.add_argument("--adapter-in", default="", help="dpo/bench 阶段载入的 adapter")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--dry", action="store_true", help="tiny backbone 结构自检")
    p.add_argument("--no-grad-ckpt", action="store_true", help="关闭梯度检查点")
    p.add_argument("--cpu", action="store_true", help="强制 CPU (结构自检用, 不碰 NPU)")
    return p.parse_args()


# ----------------------------------------------------------------- LoRA (A08 同源 + enabled 开关)
class LoRALinear(nn.Module):
    """base (frozen, bf16) + fp32 低秩支路; enabled=False 时纯 base (DPO 参考模型)."""

    def __init__(self, base: nn.Linear, r: int, alpha: int, dropout: float):
        super().__init__()
        self.base = base
        for prm in self.base.parameters():
            prm.requires_grad_(False)
        in_f, out_f = base.in_features, base.out_features
        self.r, self.scale = r, alpha / r
        A = torch.empty(r, in_f, dtype=torch.float32)
        nn.init.kaiming_uniform_(A, a=math.sqrt(5))
        self.lora_A = nn.Parameter(A)
        self.lora_B = nn.Parameter(torch.zeros(out_f, r, dtype=torch.float32))
        self.drop = nn.Dropout(dropout)
        self.enabled = True

    def set_enabled(self, flag: bool):
        self.enabled = flag

    def forward(self, x):
        out = self.base(x)
        if not self.enabled:
            return out
        dx = F.linear(F.linear(self.drop(x.float()), self.lora_A), self.lora_B)
        return out + (dx * self.scale).to(out.dtype)


def iter_lora_modules(backbone):
    for m in backbone.modules():
        if isinstance(m, LoRALinear):
            yield m


def find_and_wrap_lora(backbone, r, alpha, dropout):
    """与 A08 相同: linear_attn/self_attn 投影 + MLP 全 linear。"""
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
    trainable = sum(prm.numel() for prm in backbone.parameters() if prm.requires_grad)
    total = sum(prm.numel() for prm in backbone.parameters())
    print(f"[lora] wrapped={n_wrapped} trainable={trainable:,} / total={total:,} "
          f"({100.0 * trainable / total:.3f}%)")
    return trainable


@contextlib.contextmanager
def lora_disabled(backbone):
    mods = list(iter_lora_modules(backbone))
    for m in mods:
        m.set_enabled(False)
    try:
        yield
    finally:
        for m in mods:
            m.set_enabled(True)


def save_adapter(backbone, path):
    from safetensors.torch import save_file
    ad = {k: v.detach().cpu().contiguous() for k, v in backbone.state_dict().items()
          if "lora_A" in k or "lora_B" in k}
    save_file(ad, path)
    print(f"[save] adapter -> {path} ({len(ad)} tensors)")


def load_adapter(backbone, path):
    from safetensors.torch import load_file
    ad = load_file(path)
    sd = backbone.state_dict()
    n = 0
    for k, v in ad.items():
        if k in sd:
            sd[k].copy_(v.to(sd[k].dtype))
            n += 1
    print(f"[load-adapter] {n}/{len(ad)} tensors from {path}")


# ----------------------------------------------------------------- TextLM = backbone + lm_head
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

    @torch.no_grad()
    def greedy_generate(self, input_ids, max_new_tokens=256, eos_token_id=1):
        """手写贪心循环 (DynamicCache); 返回生成 token 列表 (不含 prompt).

        修复 (2026-12-24): 原版逐 token 循环首步只喂 prompt 末 token (ids[:,-1:]),
        全指令上下文 [P0..Pk-1] 从未进 cache -> 模型只看见一个 token -> 退化成与
        指令无关的记忆化不动点 (bench 全 0%, 50/50 样本输出同一段 LeetCode)。现先
        prefill 全 prompt 建 cache (与 model.generate 内部一致), 再逐 token decode。
        """
        from transformers import DynamicCache
        # 必须带 config: hybrid linear-attention 模型按 config 预注册每层缓存
        # (LinearAttentionCacheLayerMixin 等); 裸 DynamicCache() 的 layers 为空,
        # update_conv_state 索引即 IndexError (modeling_qwen3_5.py:1243 同理).
        cache = DynamicCache(config=self.backbone.config)
        device = input_ids.device
        # ---- prefill: 处理完整 prompt, 建立含全指令上下文的 cache ----
        out = self.backbone(input_ids=input_ids, past_key_values=cache, use_cache=True)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        nxt = int(self.lm_head(h[:, -1]).argmax(-1).item())
        generated = []
        while nxt != eos_token_id and len(generated) < max_new_tokens:
            generated.append(nxt)
            out = self.backbone(input_ids=torch.tensor([[nxt]], device=device),
                                past_key_values=cache, use_cache=True)
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            nxt = int(self.lm_head(h[:, -1]).argmax(-1).item())
        return generated


def attach_lm_head(backbone, args, device, dtype):
    """Qwen3_5TextModel 无 lm_head — 从 ckpt 载入或共享 embed (tied)."""
    cfg = backbone.config
    hidden = cfg.hidden_size
    tied = bool(getattr(cfg, "tie_word_embeddings", False))
    vocab = int(getattr(cfg, "vocab_size", 0)) or len(backbone.get_input_embeddings().weight)
    lm = nn.Linear(hidden, vocab, bias=False).to(device)
    for prm in lm.parameters():
        prm.requires_grad_(False)
    if tied:
        with torch.no_grad():
            lm.weight.copy_(backbone.get_input_embeddings().weight)
        print("[lm_head] tied -> 共享 embed_tokens 权重")
        return lm
    # 从 ckpt safetensors 扫描 lm_head 键 (多模态 wrapper 顶层)
    import glob
    from safetensors import safe_open
    hit = None
    for idx_path in (os.path.join(args.model, "model.safetensors.index.json"),):
        if os.path.exists(idx_path):
            with open(idx_path) as f:
                wm = json.load(f).get("weight_map", {})
            for k in wm:
                if k.endswith("lm_head.weight"):
                    hit = (k, wm[k])
                    break
    files = sorted(glob.glob(os.path.join(args.model, "*.safetensors")))
    if hit is None:  # 无 index: 直接逐文件找
        for fp in files:
            with safe_open(fp, framework="pt") as f:
                for k in f.keys():
                    if k.endswith("lm_head.weight"):
                        hit = (k, os.path.basename(fp))
                        break
            if hit:
                break
    if hit is None:
        raise RuntimeError(f"ckpt 中找不到 lm_head.weight 且 tie_word_embeddings=False "
                           f"(model={args.model})")
    k, fname = hit
    with safe_open(os.path.join(args.model, fname), framework="pt") as f:
        w = f.get_tensor(k)
    with torch.no_grad():
        lm.weight.copy_(w.to(device=device, dtype=dtype))
    print(f"[lm_head] 从 {fname}:{k} 载入 shape={tuple(w.shape)}")
    return lm


def load_real(args, device, dtype):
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
    text_cfg.use_cache = True  # benchmark 生成需要 cache
    try:
        backbone = Qwen3_5TextModel.from_pretrained(
            args.model, config=text_cfg, dtype=dtype, low_cpu_mem_usage=True,
            key_mapping={r"^model\.language_model\.": ""})
    except (TypeError, ValueError):
        backbone = Qwen3_5TextModel.from_pretrained(
            args.model, config=text_cfg, dtype=dtype, low_cpu_mem_usage=True)
    backbone = backbone.to(device)
    lm_head = attach_lm_head(backbone, args, device, dtype)
    model = TextLM(backbone, lm_head).to(device)
    print(f"[load] layers={len(backbone.layers)} vocab={vocab_of(backbone)} "
          f"params={sum(prm.numel() for prm in backbone.parameters()):,}")
    return model, tok


def vocab_of(backbone):
    return backbone.get_input_embeddings().weight.shape[0]


# ----------------------------------------------------------------- tiny (--dry)
def tiny_model(device, dtype):
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
    keep = 8
    layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                   for i in range(keep)]
    cfg = Qwen3_5TextConfig(
        vocab_size=512, hidden_size=64, intermediate_size=128,
        num_hidden_layers=keep, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
        layer_types=layer_types, use_cache=True, tie_word_embeddings=True)
    backbone = Qwen3_5TextModel(cfg).to(device, dtype)
    lm_head = attach_lm_head_tiny(backbone, device, dtype)
    return TextLM(backbone, lm_head), TinyTokenizer()


def attach_lm_head_tiny(backbone, device, dtype):
    cfg = backbone.config
    lm = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False).to(device, dtype)
    for prm in lm.parameters():
        prm.requires_grad_(False)
    with torch.no_grad():
        lm.weight.copy_(backbone.get_input_embeddings().weight)
    return lm


class TinyTokenizer:
    """--dry 用的空格分词器 (vocab 与 tiny_backbone 的 512 对齐)."""

    def __init__(self):
        self.vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
        self.pad_token_id, self.eos_token_id = 0, 1

    def encode(self, text, max_length=512):
        row = [self.vocab.get(w, 2) for w in str(text).split()[:max_length]]
        return row or [2]

    def __call__(self, text, add_special_tokens=False, **kw):
        return {"input_ids": self.encode(text, max_length=kw.get("max_length", 512))}

    def decode(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return " ".join(inv.get(int(i), "<unk>") for i in ids)


# ----------------------------------------------------------------- 数据
def read_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_prompt(tok, instruction):
    """chat template (enable_thinking=False); 失败则回退 im_start 原始格式."""
    try:
        return tok.apply_chat_template(
            [{"role": "user", "content": instruction}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": instruction}],
                tokenize=False, add_generation_prompt=True)
        except Exception:
            return f"<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n"


def encode_sft_batch(rows, tok, seqlen, device):
    """prompt 段 label=-100, response 段监督; 右 pad."""
    ids_list, labels_list = [], []
    for r in rows:
        prompt = build_prompt(tok, r["instruction"])
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        r_ids = tok(r["response"], add_special_tokens=False)["input_ids"]
        ids = p_ids + r_ids
        labels = [-100] * len(p_ids) + r_ids
        if len(ids) > seqlen:  # 截断保 response 尾部
            cut = len(ids) - seqlen
            ids, labels = ids[cut:], labels[cut:]
        ids_list.append(ids[:seqlen])
        labels_list.append(labels[:seqlen])
    width = max(len(x) for x in ids_list)
    pad = tok.pad_token_id
    input_ids = torch.full((len(ids_list), width), pad, dtype=torch.long)
    labels = torch.full((len(ids_list), width), -100, dtype=torch.long)
    attn = torch.zeros((len(ids_list), width), dtype=torch.long)
    for i, (ids, lab) in enumerate(zip(ids_list, labels_list)):
        input_ids[i, :len(ids)] = torch.tensor(ids)
        labels[i, :len(lab)] = torch.tensor(lab)
        attn[i, :len(ids)] = 1
    return (input_ids.to(device), attn.to(device), labels.to(device))


def seq_logps(model, input_ids, attention_mask, labels):
    """response 段 token log-prob 之和. logits fp32 gather."""
    logits, _ = model(input_ids, attention_mask)
    logits = logits.float()
    shift_logits = logits[:, :-1]
    shift_ids = input_ids[:, 1:]
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    tok_lp = shift_logits.gather(2, shift_ids.unsqueeze(2)).squeeze(2)  # [B,T-1]
    tok_lp = torch.log_softmax(tok_lp, dim=-1)
    return (tok_lp * mask).sum(1)


def encode_dpo_batch(rows, tok, seqlen, device):
    """返回 (prompt+chosen, prompt+rejected, label_chosen, label_rejected)."""
    pairs = []
    for r in rows:
        prompt = build_prompt(tok, r["instruction"])
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        for key in ("response", "rejected"):
            ids = p_ids + tok(r[key], add_special_tokens=False)["input_ids"]
            labels = [-100] * len(p_ids) + tok(r[key], add_special_tokens=False)["input_ids"]
            if len(ids) > seqlen:
                cut = len(ids) - seqlen
                ids, labels = ids[cut:], labels[cut:]
            pairs.append((ids[:seqlen], labels[:seqlen]))
    n = len(rows)
    ch = pairs[0::2]
    rj = pairs[1::2]

    def stack(side):
        width = max(len(x[0]) for x in side)
        input_ids = torch.full((n, width), tok.pad_token_id, dtype=torch.long)
        labels = torch.full((n, width), -100, dtype=torch.long)
        attn = torch.zeros((n, width), dtype=torch.long)
        for i, (ids, lab) in enumerate(side):
            input_ids[i, :len(ids)] = torch.tensor(ids)
            labels[i, :len(lab)] = torch.tensor(lab)
            attn[i, :len(ids)] = 1
        return input_ids.to(device), attn.to(device), labels.to(device)

    return (*stack(ch), *stack(rj))


# ----------------------------------------------------------------- benchmark
def run_bench(model, tok, bench_rows, tag, max_new, device, rec_path=None):
    """贪心生成 + verify_all 合规判定. 返回逐条记录.

    RESUME 2026-12-24: 逐样本 JSONL 增量落盘(append+flush), 配置内断点续跑——
    线性注意力回落致 ~26s/样本, 单配置 600 样本 ~4.3h > 回收窗口(12-55min),
    旧实现仅整配置落盘 => 回收即清零, 永远跑不完。
    """
    from collections import defaultdict
    recs = []
    done_ids = set()
    if rec_path and os.path.exists(rec_path):
        try:
            with open(rec_path) as _f:
                for _line in _f:
                    _line = _line.strip()
                    if _line:
                        _r = json.loads(_line)
                        recs.append(_r)
                        done_ids.add(_r["id"])
            print(f"[bench:{tag}] resume: {len(done_ids)} samples already done", flush=True)
        except Exception:
            recs, done_ids = [], set()
    t0 = time.time()
    eos = tok.eos_token_id if tok.eos_token_id is not None else 1
    _rf = open(rec_path, "a") if rec_path else None
    for i, r in enumerate(bench_rows):
        rid = r.get("id", i)
        if rid in done_ids:
            continue
        prompt = build_prompt(tok, r["instruction"])
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        inp = torch.tensor([p_ids], device=device)
        gen = model.greedy_generate(inp, max_new_tokens=max_new, eos_token_id=eos)
        text = tok.decode(gen)
        ok = bool(verify_all(r["constraints"], text)) if gen else False
        types = tuple(sorted({c["type"] for c in r["constraints"]}))
        vis = any(t in VISIBLE for t in types)
        rec = {"id": rid, "family": r.get("family", "?"),
               "constraint_types": list(types), "visible": vis,
               "compliant": ok, "n_out": len(gen), "text": text[:400]}
        recs.append(rec)
        if _rf is not None:
            _rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            _rf.flush()
        if len(recs) % 10 == 0:
            print(f"[bench:{tag}] {len(recs)}/{len(bench_rows)} "
                  f"rate={sum(x['compliant'] for x in recs) / len(recs):.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    if _rf is not None:
        _rf.close()
    by_type = defaultdict(lambda: [0, 0])
    by_family = defaultdict(lambda: [0, 0])
    grp = {"visible": [0, 0], "heldout": [0, 0]}
    for rec in recs:
        for t in rec["constraint_types"]:
            by_type[t][0] += int(rec["compliant"])
            by_type[t][1] += 1
        by_family[rec["family"]][0] += int(rec["compliant"])
        by_family[rec["family"]][1] += 1
        key = "visible" if rec["visible"] else "heldout"
        grp[key][0] += int(rec["compliant"])
        grp[key][1] += 1
    n = len(recs)
    summary = {
        "tag": tag, "n": n,
        "overall": round(sum(r["compliant"] for r in recs) / max(1, n), 4),
        "by_type": {k: {"compliant": v[0], "n": v[1], "rate": round(v[0] / v[1], 4)}
                    for k, v in sorted(by_type.items())},
        "by_family": {k: {"compliant": v[0], "n": v[1], "rate": round(v[0] / v[1], 4)}
                      for k, v in sorted(by_family.items())},
        "visible": {"compliant": grp["visible"][0], "n": grp["visible"][1],
                    "rate": round(grp["visible"][0] / max(1, grp["visible"][1]), 4)},
        "heldout": {"compliant": grp["heldout"][0], "n": grp["heldout"][1],
                    "rate": round(grp["heldout"][0] / max(1, grp["heldout"][1]), 4)},
        "mean_out_tokens": round(sum(r["n_out"] for r in recs) / max(1, n), 1),
        "bench_s": round(time.time() - t0, 1),
    }
    print(f"[bench:{tag}] overall={summary['overall']} "
          f"visible={summary['visible']['rate']} heldout={summary['heldout']['rate']}")
    return summary, recs


# ----------------------------------------------------------------- main
def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    use_npu = torch.npu.is_available() and not args.cpu
    device = torch.device("npu:0" if use_npu else "cpu")
    if use_npu:
        import torch_npu  # noqa: F401
        torch.npu.manual_seed(args.seed)
    dtype = torch.bfloat16 if use_npu else torch.float32
    print(f"[env] device={device} dtype={dtype} torch={torch.__version__} stage={args.stage}")
    t_start = time.time()

    if args.dry:
        model, tok = tiny_model(device, dtype)
        sft_rows = [{"instruction": f"任务{i} 要求：必须包含词甲。",
                     "response": f"回答{i} 词甲 内容", "family": "qa",
                     "constraints": [{"type": "include_kw", "param": "词甲"}]}
                    for i in range(24)]
        dpo_rows = [{"instruction": r["instruction"], "response": r["response"],
                     "rejected": r["response"] + " 乙", "family": "qa",
                     "constraints": r["constraints"]} for r in sft_rows[:12]]
        bench_rows = sft_rows[:6]
    else:
        model, tok = load_real(args, device, dtype)
        sft_rows = read_jsonl(args.sft_file)
        dpo_rows = read_jsonl(args.dpo_file)
        bench_rows = read_jsonl(args.bench_file)
        random.Random(args.seed).shuffle(sft_rows)
        if args.bench_limit:
            # FIX 2026-12-24: 原版 bench_rows[:limit] 只取文件前 N 行; bench.jsonl 按类型
            # 排序 (max_chars 在前) -> 只测到一类, 其余 9 类 (含 4 未见约束) 全没测, 任务
            # 核心 (未见约束泛化) 落空。现按主约束类型分层轮转采样, 均衡覆盖全部类型。
            from collections import defaultdict
            by_type = defaultdict(list)
            for r in bench_rows:
                cs = r.get("constraints") or []
                key = cs[0].get("type", "?") if cs and isinstance(cs[0], dict) else "?"
                by_type[key].append(r)
            groups = [by_type[k] for k in sorted(by_type)]
            sampled, i = [], 0
            while len(sampled) < args.bench_limit and any(i < len(g) for g in groups):
                for g in groups:
                    if i < len(g) and len(sampled) < args.bench_limit:
                        sampled.append(g[i])
                i += 1
            bench_rows = sampled
            print(f"[data] bench stratified: {len(bench_rows)} rows, {len(groups)} types: "
                  + ", ".join(f"{k}={len(v)}" for k, v in sorted(by_type.items())))
        print(f"[data] sft={len(sft_rows)} dpo={len(dpo_rows)} bench={len(bench_rows)}")

    find_and_wrap_lora(model.backbone, args.lora_r, args.lora_alpha, args.lora_dropout)
    # FIX 2026-12-24: find_and_wrap_lora 在 load_real 内部 .to(device) 之后调用, 新建的
    # lora_A/B (CPU fp32) 没上 NPU → 首个 forward device mismatch (ERR99999, 05:50 首跑即此因)。
    # A08 同款代码在 wrap 后对分类器整体 .to(device), A09 移植时丢了这步。wrap 后补一次
    # .to(device) (只搬设备不改 dtype; Parameter 对象不变, 优化器引用仍有效)。
    model.to(device)
    if not args.dry and not args.no_grad_ckpt:
        try:
            model.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            print("[ckpt] gradient checkpointing on (use_reentrant=False)")
        except Exception as e:
            print(f"[ckpt] unavailable ({e}); continue without")
    lora_params = [prm for nm, prm in model.named_parameters()
                   if prm.requires_grad and ("lora_A" in nm or "lora_B" in nm)]
    if args.adapter_in:
        load_adapter(model.backbone, args.adapter_in)

    metrics = {"tag": os.path.basename(args.out), "model": args.model, "dry": args.dry,
               "stage": args.stage, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha,
               "seed": args.seed, "seqlen": args.seqlen,
               "n_sft": len(sft_rows), "n_dpo": len(dpo_rows), "n_bench": len(bench_rows)}

    # ---------------- Stage1 SFT
    if args.stage in ("sft", "full"):
        n_val = max(4, len(sft_rows) // 10)
        val_rows, tr_rows = sft_rows[:n_val], sft_rows[n_val:]
        bs, ga = args.batch_size, args.grad_accum
        steps_per_epoch = max(1, math.ceil(len(tr_rows) / (bs * ga)))
        total_steps = steps_per_epoch * args.epochs
        warmup = max(1, int(0.1 * total_steps))

        def lr_lambda(step):
            if step < warmup:
                return step / warmup
            prog = (step - warmup) / max(1, total_steps - warmup)
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

        opt = torch.optim.AdamW(lora_params, lr=args.lr_adapter, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

        def sft_loss(rows):
            ii, am, lb = encode_sft_batch(rows, tok, args.seqlen, device)
            logits, _ = model(ii, am)
            logits = logits.float()
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                   lb[:, 1:].reshape(-1), ignore_index=-100)
            n_sup = int((lb[:, 1:] != -100).sum().item())
            return loss, n_sup

        history = []
        gstep = 0
        for ep in range(args.epochs):
            model.train()
            opt.zero_grad(set_to_none=True)
            order = list(range(len(tr_rows)))
            random.Random(args.seed + ep).shuffle(order)
            ep_loss, ep_ntok, t0 = 0.0, 0, time.time()
            micro = 0
            for s in range(0, len(order), bs):
                batch = [tr_rows[i] for i in order[s:s + bs]]
                loss, n_sup = sft_loss(batch)
                (loss / ga).backward()
                ep_loss += loss.item() * len(batch)
                ep_ntok += n_sup
                micro += 1
                if micro % ga == 0:
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                    gstep += 1
            model.eval()
            with torch.no_grad():
                vloss, _ = sft_loss(val_rows[:16])
            dt = time.time() - t0
            rec = {"epoch": ep + 1, "train_loss": round(ep_loss / len(tr_rows), 4),
                   "val_loss": round(vloss.item(), 4), "epoch_s": round(dt, 1),
                   "tok_s": round(ep_ntok / max(dt, 1e-9), 1), "gstep": gstep}
            history.append(rec)
            print(f"[sft epoch {ep + 1}/{args.epochs}] {rec}", flush=True)
            save_adapter(model.backbone, os.path.join(args.out, "lora_sft.safetensors"))
        metrics["sft_history"] = history

    # ---------------- Stage2 DPO
    if args.stage in ("dpo", "full"):
        beta = args.dpo_beta
        bs, ga = args.dpo_batch_size, args.dpo_grad_accum
        pairs_n = len(dpo_rows)
        steps_per_epoch = max(1, math.ceil(pairs_n / (bs * ga)))
        total_steps = steps_per_epoch * args.dpo_epochs
        warmup = max(1, int(0.1 * total_steps))

        def lr_lambda(step):
            if step < warmup:
                return step / warmup
            prog = (step - warmup) / max(1, total_steps - warmup)
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

        opt = torch.optim.AdamW(lora_params, lr=args.dpo_lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

        history = []
        gstep = 0
        margins = []
        # RESUME 2026-12-24: 容器 ~30min 回收周期 < DPO 总时长(~30min), 支持断点续跑。
        # opt 状态经 state_dict 恢复; LambdaLR 的 lr_lambda 是局部闭包不可 pickle,
        # 调度器用 step()×gstep 重建位置。仅接受 .safetensors/.state.pt 配对的 ckpt。
        _cks = []
        if os.path.isdir(args.out):
            _cks = [f for f in os.listdir(args.out)
                    if f.startswith("lora_dpo_ckpt") and f.endswith(".state.pt")
                    and os.path.exists(os.path.join(args.out,
                                           f[:-len(".state.pt")] + ".safetensors"))]
        if _cks:
            _g = lambda f: int(f[len("lora_dpo_ckpt"):-len(".state.pt")])
            _latest = max(_cks, key=_g)
            _st = torch.load(os.path.join(args.out, _latest), map_location="cpu")
            opt.load_state_dict(_st["opt"])
            gstep = int(_st["gstep"])
            for _ in range(gstep):
                sched.step()
            print(f"[dpo resume] latest={_latest} gstep={gstep} (skip {gstep * bs * ga} pairs)", flush=True)
        for ep in range(args.dpo_epochs):
            model.train()
            opt.zero_grad(set_to_none=True)
            order = list(range(pairs_n))
            random.Random(args.seed + 100 + ep).shuffle(order)
            ep_loss, t0 = 0.0, time.time()
            accs = []
            micro = 0
            _skip = min(pairs_n, gstep * bs * ga)
            _n_tr = max(1, pairs_n - _skip)
            for s in range(_skip, pairs_n, bs):
                batch = [dpo_rows[i] for i in order[s:s + bs]]
                ch_ids, ch_am, ch_lb, rj_ids, rj_am, rj_lb = encode_dpo_batch(
                    batch, tok, args.seqlen, device)
                with torch.no_grad():
                    with lora_disabled(model.backbone):
                        ref_ch = seq_logps(model, ch_ids, ch_am, ch_lb)
                        ref_rj = seq_logps(model, rj_ids, rj_am, rj_lb)
                pol_ch = seq_logps(model, ch_ids, ch_am, ch_lb)
                pol_rj = seq_logps(model, rj_ids, rj_am, rj_lb)
                logps = beta * ((pol_ch - ref_ch) - (pol_rj - ref_rj))
                loss = -F.logsigmoid(logps).mean()
                (loss / ga).backward()
                ep_loss += loss.item() * len(batch)
                accs.append((logps > 0).float().mean().item())
                margins.append(((pol_ch - pol_rj) - (ref_ch - ref_rj)).mean().item())
                micro += 1
                if micro % ga == 0:
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                    gstep += 1
                    # 每 10 gstep(=80 pairs, ~3min)存检查点: 先 adapter 后 state,
                    # 两文件配对才算有效(恢复端校验), 回收杀死时最多丢 10 gstep。
                    if gstep % 10 == 0:
                        save_adapter(model.backbone, os.path.join(args.out, f"lora_dpo_ckpt{gstep}.safetensors"))
                        torch.save({"opt": opt.state_dict(), "gstep": gstep},
                                   os.path.join(args.out, f"lora_dpo_ckpt{gstep}.state.pt"))
                        print(f"[dpo ckpt] gstep={gstep}/{steps_per_epoch} pairs={gstep * bs * ga}/{pairs_n}", flush=True)
            dt = time.time() - t0
            rec = {"epoch": ep + 1, "train_loss": round(ep_loss / _n_tr, 4),
                   "reward_acc": round(sum(accs) / max(1, len(accs)), 4),
                   "reward_margin": round(sum(margins) / max(1, len(margins)), 4),
                   "epoch_s": round(dt, 1), "gstep": gstep}
            history.append(rec)
            print(f"[dpo epoch {ep + 1}/{args.dpo_epochs}] {rec}", flush=True)
            save_adapter(model.backbone, os.path.join(args.out, "lora_dpo.safetensors"))
        metrics["dpo_history"] = history

    # ---------------- Benchmark (base / sft / full)
    if args.stage in ("bench", "full"):
        bench_summaries = {}
        sft_path = os.path.join(args.out, "lora_sft.safetensors")
        dpo_path = os.path.join(args.out, "lora_dpo.safetensors")
        _brec = os.path.join(args.out, "bench_records.json")
        # RESUME 2026-12-24: bench 三配置总时长 ~60-90min > 回收窗口,
        # 每配置完成即落盘 bench_records.json, 续跑时跳过已完成配置。
        if os.path.exists(_brec):
            try:
                bench_summaries = json.load(open(_brec))
                print(f"[bench resume] already have {sorted(bench_summaries)}", flush=True)
            except Exception:
                bench_summaries = {}
        def _dump_bench():
            with open(_brec, "w") as _f:
                json.dump(bench_summaries, _f, ensure_ascii=False, indent=1)
        # base: LoRA 关闭 = 纯 base (训练后内存中仍有 adapter, 关闭即回 base)
        if "base" not in bench_summaries:
            with lora_disabled(model.backbone):
                model.eval()
                s, _ = run_bench(model, tok, bench_rows, "base", args.bench_max_new, device,
                                 rec_path=os.path.join(args.out, "bench_partial_base.jsonl"))
            bench_summaries["base"] = s
            _dump_bench()
        # sft: 载入 SFT adapter (full 阶段此时内存是 DPO 后权重, 必须重载)
        if os.path.exists(sft_path) and "sft" not in bench_summaries:
            load_adapter(model.backbone, sft_path)
            model.eval()
            s, _ = run_bench(model, tok, bench_rows, "sft", args.bench_max_new, device,
                             rec_path=os.path.join(args.out, "bench_partial_sft.jsonl"))
            bench_summaries["sft"] = s
            _dump_bench()
        # full: 载入 SFT+DPO adapter
        if os.path.exists(dpo_path) and "full" not in bench_summaries:
            load_adapter(model.backbone, dpo_path)
            model.eval()
            s, _ = run_bench(model, tok, bench_rows, "full", args.bench_max_new, device,
                             rec_path=os.path.join(args.out, "bench_partial_full.jsonl"))
            bench_summaries["full"] = s
            _dump_bench()
        # 泛化 gap
        def gain(cfg, grp):
            if cfg in bench_summaries and "base" in bench_summaries:
                return (bench_summaries[cfg][grp]["rate"]
                        - bench_summaries["base"][grp]["rate"])
            return None
        metrics["bench"] = bench_summaries
        metrics["generalization_gap"] = {
            cfg: {"visible_gain": gain(cfg, "visible"), "heldout_gain": gain(cfg, "heldout"),
                  "gap": (None if gain(cfg, "visible") is None or gain(cfg, "heldout") is None
                          else round(gain(cfg, "visible") - gain(cfg, "heldout"), 4))}
            for cfg in ("sft", "full")}
        with open(os.path.join(args.out, "bench_records.json"), "w") as f:
            json.dump(bench_summaries, f, ensure_ascii=False, indent=1)

    # ---------------- metrics
    peak = 0.0
    if use_npu:
        try:
            peak = torch_npu.npu.max_memory_allocated() / 1e9
        except Exception:
            pass
    metrics.update({"train_s": round(time.time() - t_start, 1),
                    "peak_alloc_GB": round(peak, 2), "device": str(device),
                    "torch": torch.__version__})
    with open(os.path.join(args.out, "a09_metrics.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1)
    print(f"[done] {metrics['train_s']}s peak={peak:.2f}GB -> {args.out}/a09_metrics.json")
    print("A09-DONE")


if __name__ == "__main__":
    main()
