#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
A11 评测：在 A10 的 60 题探针（Equation/Roman/Gravity 各 20）上评测治疗后的模型。

复用 a10_diagnose.py 的 PROBES / extract / is_equal / loop_detected，判定口径
（correct > loop > truncated > format_violation > wrong_answer）与 A10 完全一致，
因此本评测分数可直接与 A10 基线对照（治疗前 vs 治疗后）。

--adapter base 时评测未治疗基线（用于同脚本复现 A10 数字）；否则加载 LoRA adapter。

用法:
  python eval_a11.py --adapter base --tag a11_base                       # 治疗前
  python eval_a11.py --adapter /root/work/results_a11/a11_sft_adapter --tag a11_sft   # 治疗后
"""
import argparse, json, os, sys, time
import torch
import torch_npu

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="/root/work/models/Qwen3-0.6B")
    ap.add_argument("--adapter", required=True, help="LoRA adapter 目录; 'base'=未治疗基线")
    ap.add_argument("--tag", default="a11_sft")
    ap.add_argument("--out", default="/root/work/results_a11")
    ap.add_argument("--device", default="npu:0")
    args = ap.parse_args()
    dev = str(args.device)
    torch.npu.set_device(int(dev.split(":")[-1]) if ":" in dev else int(dev))
    os.makedirs(args.out, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    from a10_diagnose import PROBES, extract, is_equal, loop_detected
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16,
                                                 trust_remote_code=True)
    if args.adapter != "base":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        print("[a11-eval] loaded adapter: %s" % args.adapter, flush=True)
    model.to(dev).eval()

    model_tag = "Qwen3-0.6B" if args.adapter == "base" else "Qwen3-0.6B-" + args.tag
    bs = 12 if "0.6B" in model_tag else 6
    results = []
    t0 = time.time()
    for thinking in (False, True):
        max_new = 512 if not thinking else 1536
        for bi in range(0, len(PROBES), bs):
            chunk = PROBES[bi:bi + bs]
            prompts = [tok.apply_chat_template([{"role": "user", "content": p["q"]}],
                       tokenize=False, add_generation_prompt=True, enable_thinking=thinking) for p in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True, padding_side="left").to(dev)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            gen = out[:, enc["input_ids"].shape[1]:]
            texts = tok.batch_decode(gen, skip_special_tokens=True)
            for p, txt in zip(chunk, texts):
                got, ok_fmt = extract(p["kind"], txt)
                correct = ok_fmt and is_equal(p["expect"], got, p["kind"])
                lp = loop_detected(txt)
                truncated = (len(txt) > 0 and not ok_fmt and not correct and max_new >= 1500
                             and len(tok.encode(txt)) >= max_new - 4)
                if correct: verdict = "correct"
                elif lp: verdict = "loop"
                elif truncated: verdict = "truncated"
                elif not ok_fmt: verdict = "format_violation"
                else: verdict = "wrong_answer"
                results.append(dict(model=model_tag, tag=args.tag, thinking=thinking, cat=p["cat"],
                                    question=p["q"], expect=p["expect"], extracted=got,
                                    format_ok=ok_fmt, loop=lp, verdict=verdict,
                                    n_out_tokens=len(tok.encode(txt)), out_len=len(txt), output=txt))
        print("[a11-eval %s] thinking=%s done (%.0fs)" % (args.tag, thinking, time.time() - t0), flush=True)

    # 汇总（与 a10 同结构）
    summary = {}
    for r in results:
        key = "|".join([r["tag"], "on" if r["thinking"] else "off", r["cat"]])
        s = summary.setdefault(key, dict(n=0, correct=0, loop=0, truncated=0, format_violation=0, wrong_answer=0))
        s["n"] += 1
        s[r["verdict"]] += 1
    for k, v in summary.items():
        v["acc"] = round(v["correct"] / max(1, v["n"]), 3)
        v["mean_out_tokens"] = round(sum(r["n_out_tokens"] for r in results
                                         if "|".join([r["tag"], "on" if r["thinking"] else "off", r["cat"]]) == k)
                                     / max(1, v["n"]), 1)
    spath = os.path.join(args.out, "a11_%s_summary.json" % args.tag)
    with open(spath, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    rpath = os.path.join(args.out, "a11_%s.jsonl" % args.tag)
    with open(rpath, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # 打印 thinking-off 总正确数(核心指标)
    off_tot = sum(v["correct"] for k, v in summary.items() if "|off|" in k)
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    print("A11-EVAL-DONE", args.tag, "thinking-off correct=%d/60" % off_tot, flush=True)
    print("SAVED", rpath, spath, flush=True)

if __name__ == "__main__":
    main()