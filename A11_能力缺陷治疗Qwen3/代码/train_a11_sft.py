#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
A11 SFT 治疗：在"格式正确的简洁解答"数据上 LoRA 微调 Qwen3-0.6B。

针对 A10 诊断的头号缺陷（format_violation：会做但没按格式输出），用定向 SFT
注入格式遵循行为。训练数据由 dataset_a11.py 生成（系数随机，与 A10 评测 60 探针
不重叠）。prompt 用与 A10 评测一致的 chat template（enable_thinking=False），
loss 只回传到解答部分（prompt 部分 mask 为 -100）。

用法:
  python train_a11_sft.py --data a11_treatment.jsonl --tag a11_sft --out /root/work/results_a11
依赖: pydeps transformers 4.51.3 + peft 0.4.0 + torch_npu 2.4
"""
import argparse, json, math, os, time
import torch
import torch_npu

def build_examples(tok, rows, seqlen):
    """chat template(enable_thinking=False) 构 prompt; 只学 solution 段。"""
    examples = []
    for r in rows:
        prompt = tok.apply_chat_template([{"role": "user", "content": r["q"]}],
                                         tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        full = prompt + r["solution"] + tok.eos_token
        ids = tok(full, add_special_tokens=False)["input_ids"]
        plen = len(tok(prompt, add_special_tokens=False)["input_ids"])
        ids = ids[:seqlen]
        labels = [-100] * min(plen, seqlen) + ids[min(plen, seqlen):]
        # 截断后 labels 与 ids 等长
        labels = labels[:len(ids)]
        if len(labels) < len(ids):
            labels += [-100] * (len(ids) - len(labels))
        examples.append((ids, labels))
    return examples

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="/root/work/models/Qwen3-0.6B")
    ap.add_argument("--data", default="a11_treatment.jsonl")
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--gradaccum", type=int, default=8)
    ap.add_argument("--tag", default="a11_sft")
    ap.add_argument("--out", default="/root/work/results_a11")
    args = ap.parse_args()
    torch.npu.set_device(0)
    os.makedirs(args.out, exist_ok=True)

    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    examples = build_examples(tok, rows, args.seqlen)
    print("[a11] loaded %d treatment examples" % len(examples), flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16,
                                                 trust_remote_code=True)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    targets = [t.strip() for t in args.targets.split(",")]
    lc = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout,
                    target_modules=targets, task_type="CAUSAL_LM")
    model = get_peft_model(model, lc)
    model.to("npu:0")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print("[a11] trainable=%d (%.3f%%) / total=%d" % (trainable, 100.0 * trainable / total, total), flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    micro = 0
    step = 0
    losses = []
    total_steps = max(1, int(math.ceil(len(examples) / args.gradaccum)) * int(math.ceil(args.epochs)))
    t0 = time.time()
    for ep in range(int(math.ceil(args.epochs))):
        order = list(range(len(examples)))
        torch.manual_seed(1234 + ep)
        order = order[::-1] if ep % 2 else order  # 简单扰动, 固定可复现
        opt.zero_grad()
        for idx in order:
            ids, labels = examples[idx]
            n = max(len(ids), 1)
            pad = args.seqlen - n
            input_ids = torch.tensor([ids + [tok.pad_token_id] * pad], device="npu:0")
            label_ids = torch.tensor([labels + [-100] * pad], device="npu:0")
            attn = torch.tensor([[1] * n + [0] * pad], device="npu:0")
            out = model(input_ids=input_ids, attention_mask=attn, labels=label_ids)
            (out.loss / args.gradaccum).backward()
            losses.append(float(out.loss.detach()))
            micro += 1
            if micro % args.gradaccum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad()
                step += 1
                if step % 10 == 0:
                    print("[a11] step %d/%d loss=%.4f elapsed=%.0fs" % (step, total_steps, losses[-1], time.time() - t0), flush=True)
            if step >= total_steps:
                break
        if step >= total_steps:
            break
    dt = time.time() - t0
    peak = torch_npu.npu.max_memory_allocated() / 1e9

    # 保存 adapter
    adir = os.path.join(args.out, args.tag + "_adapter")
    model.save_pretrained(adir)
    tok.save_pretrained(adir)
    res = dict(tag=args.tag, model=os.path.basename(args.model_dir), r=args.r, alpha=args.alpha,
               targets=targets, epochs=args.epochs, lr=args.lr, seqlen=args.seqlen,
               gradaccum=args.gradaccum, trainable=trainable, total_steps=step,
               mean_loss_first10=sum(losses[:10]) / max(1, min(10, len(losses))),
               mean_loss_last10=sum(losses[-10:]) / max(1, min(10, len(losses))),
               losses=losses, train_s=round(dt, 1), peak_alloc_GB=round(peak, 2),
               n_examples=len(examples), adapter_dir=adir)
    with open(os.path.join(args.out, args.tag + ".json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("[%s] DONE steps=%d loss_first10=%.4f loss_last10=%.4f peak=%.2fGB train_s=%.1f" %
          (args.tag, step, res["mean_loss_first10"], res["mean_loss_last10"], peak, dt), flush=True)
    print("A11-SFT-DONE", args.tag, flush=True)

if __name__ == "__main__":
    main()